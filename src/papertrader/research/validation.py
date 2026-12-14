"""Strategy validation: walk-forward, holdout and promotion gates.

A strategy is promoted to live paper trading only if every gate passes on data
it was not tuned on. The final paper-shadow gate (20 sessions running live
without sending orders) is checked by the runner, so it is reported here as
pending.
"""

from __future__ import annotations

import datetime as dt
import itertools
import math
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import pandas as pd

from ..backtest.costs import CostModel
from ..backtest.engine import Backtester, BacktestResult
from ..backtest.metrics import Metrics, compute
from ..data.calendar import MarketCalendar, Session
from ..risk.limits import RiskLimits
from ..strategies.base import Strategy
from .baseline import RandomEntry, make_schedule
from .registry import Registry
from .stats import bootstrap_p_value, deflated_sharpe


@dataclass(frozen=True)
class RunSpec:
    """One backtest, described by data only, so it can run in another process."""
    strategy_cls: type
    symbols: tuple[str, ...]
    params: tuple[tuple[str, Any], ...]
    start: dt.date
    end: dt.date
    cost_mult: float = 1.0
    kind: str = "backtest"
    seed: int | None = None
    schedule: dict | None = None   # set for the random-entry baseline

    def strategy(self) -> Strategy:
        if self.schedule is not None:
            return RandomEntry(list(self.symbols), self.schedule)
        return self.strategy_cls(list(self.symbols), **dict(self.params))


_WORKER: dict = {}


def _init_worker(frames, calendar, limits, costs, asset_classes, equity0) -> None:
    _WORKER.update(frames=frames, calendar=calendar, limits=limits, costs=costs, asset_classes=asset_classes, equity0=equity0)


def _run_spec(spec: RunSpec, ctx: dict | None = None) -> tuple[BacktestResult, Metrics]:
    c = ctx or _WORKER
    bt = Backtester([spec.strategy()], c["frames"], c["calendar"], limits=c["limits"], costs=c["costs"].scaled(spec.cost_mult),
                    starting_equity=c["equity0"], asset_classes=c["asset_classes"])
    res = bt.run(spec.start, spec.end)
    res.decisions = []  # not needed for validation; keeps results small between processes
    return res, compute(res, c["equity0"])


@dataclass(frozen=True)
class ValidationConfig:
    holdout_months: int = 12
    wf_train_sessions: int = 252
    wf_test_sessions: int = 63
    min_oos_trades: int = 100
    min_positive_window_share: float = 0.70
    holdout_min_sharpe: float = 0.5
    dsr_confidence: float = 0.95
    random_p_max: float = 0.05
    random_samples: int = 100
    cost_stress: float = 2.0
    param_shift: float = 0.20
    max_dd_share_of_limit: float = 0.5
    seed: int = 7
    workers: int = 1                 # processes for independent backtests; each holds a copy of the bars in memory


@dataclass
class Gate:
    name: str
    passed: bool | None          # None = pending (checked later, e.g. paper shadow)
    value: Any
    threshold: str


@dataclass
class WindowResult:
    train: tuple[dt.date, dt.date]
    test: tuple[dt.date, dt.date]
    params: dict
    metrics: Metrics


@dataclass
class ValidationReport:
    strategy_id: str
    strategy_version: str
    windows: list[WindowResult]
    oos: Metrics
    gates: list[Gate] = field(default_factory=list)
    holdout: Metrics | None = None
    notes: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return all(g.passed for g in self.gates if g.passed is not None) and self.holdout is not None


def split_holdout(sessions: Sequence[Session], months: int) -> tuple[list[Session], list[Session]]:
    if not sessions:
        return [], []
    cutoff = (pd.Timestamp(sessions[-1].date) - pd.DateOffset(months=months)).date()
    return [s for s in sessions if s.date <= cutoff], [s for s in sessions if s.date > cutoff]


def walk_forward_windows(sessions: Sequence[Session], train: int, test: int) -> list[tuple[list[Session], list[Session]]]:
    out = []
    i = train
    while i + test <= len(sessions):
        out.append((list(sessions[i - train:i]), list(sessions[i:i + test])))
        i += test
    return out


def combine(results: Sequence[BacktestResult], starting_equity: float) -> SimpleNamespace:
    """Chain several out-of-sample segments into one equity curve (returns compounded)."""
    rets, trades = [], []
    for r in results:
        if r.equity.empty:
            continue
        prev = r.equity.shift(1)
        prev.iloc[0] = starting_equity
        rets.append(r.equity / prev - 1)
        trades.extend(r.trades)
    if not rets:
        return SimpleNamespace(equity=pd.Series(dtype=float), trades=[])
    joined = pd.concat(rets).sort_index()
    return SimpleNamespace(equity=starting_equity * (1 + joined).cumprod(), trades=trades)


class Validator:
    def __init__(self, strategy_cls: type[Strategy], symbols: list[str], frames: Mapping[str, pd.DataFrame],
                 calendar: MarketCalendar, *, registry: Registry, data_hash: str, limits: RiskLimits | None = None,
                 costs: CostModel | None = None, asset_classes: Mapping[str, str] | None = None,
                 starting_equity: float = 100_000.0, param_grid: Mapping[str, Sequence[Any]] | None = None,
                 config: ValidationConfig | None = None, progress: Callable[[str], None] | None = None):
        self.cls = strategy_cls
        self.symbols = symbols
        self.frames = frames
        self.calendar = calendar
        self.registry = registry
        self.data_hash = data_hash
        self.limits = limits or RiskLimits()
        self.costs = costs or CostModel()
        self.asset_classes = asset_classes or {}
        self.equity0 = starting_equity
        self.grid = [dict(zip(param_grid, combo)) for combo in itertools.product(*param_grid.values())] if param_grid else [{}]
        self.cfg = config or ValidationConfig()
        self.progress = progress or (lambda msg: None)
        self._pool = None

    # ------------------------------------------------------------------ building blocks
    def spec(self, params: dict, start: dt.date, end: dt.date, *, cost_mult: float = 1.0, kind: str = "backtest",
             seed: int | None = None, schedule: dict | None = None) -> RunSpec:
        return RunSpec(self.cls, tuple(self.symbols), tuple(sorted(params.items())), start, end, cost_mult, kind, seed, schedule)

    def run_many(self, specs: Sequence[RunSpec]) -> list[tuple[BacktestResult, Metrics]]:
        """Run independent backtests, in parallel when ``workers`` > 1, and record each in the registry."""
        if self.cfg.workers > 1 and len(specs) > 1:
            if self._pool is None:
                import concurrent.futures as cf
                import multiprocessing as mp
                self._pool = cf.ProcessPoolExecutor(
                    max_workers=self.cfg.workers, mp_context=mp.get_context("spawn"), initializer=_init_worker,
                    initargs=(self.frames, self.calendar, self.limits, self.costs, self.asset_classes, self.equity0))
            out = list(self._pool.map(_run_spec, specs, chunksize=max(1, len(specs) // (self.cfg.workers * 8))))
        else:
            ctx = dict(frames=self.frames, calendar=self.calendar, limits=self.limits, costs=self.costs,
                       asset_classes=self.asset_classes, equity0=self.equity0)
            out = [_run_spec(sp, ctx) for sp in specs]
        for sp, (_, m) in zip(specs, out):
            strat = sp.strategy()
            self.registry.record(kind=sp.kind, strategy_id=strat.id, strategy_version=strat.version, params=strat.params,
                                 symbols=self.symbols, data_hash=self.data_hash, start=sp.start, end=sp.end,
                                 metrics=m.as_dict(), cost_multiplier=sp.cost_mult, seed=sp.seed)
        return out

    def close(self) -> None:
        if self._pool is not None:
            self._pool.shutdown()
            self._pool = None

    def backtest(self, params: dict, start: dt.date, end: dt.date, *, cost_mult: float = 1.0,
                 kind: str = "backtest", seed: int | None = None) -> tuple[BacktestResult, Metrics]:
        return self.run_many([self.spec(params, start, end, cost_mult=cost_mult, kind=kind, seed=seed)])[0]

    def walk_forward(self, sessions: Sequence[Session]) -> tuple[list[WindowResult], list[BacktestResult]]:
        splits = walk_forward_windows(sessions, self.cfg.wf_train_sessions, self.cfg.wf_test_sessions)
        best = [self.grid[0]] * len(splits)
        if len(self.grid) > 1:
            specs = [self.spec(p, tr[0].date, tr[-1].date, kind="wf-train") for tr, _ in splits for p in self.grid]
            scores = [m.sharpe if m.trades else -math.inf for _, m in self.run_many(specs)]
            g = len(self.grid)
            best = [self.grid[int(np.argmax(scores[k * g:(k + 1) * g]))] for k in range(len(splits))]
        tests = self.run_many([self.spec(best[k], te[0].date, te[-1].date, kind="wf-test") for k, (_, te) in enumerate(splits)])
        windows, oos_results = [], []
        for k, ((tr, te), (res, m)) in enumerate(zip(splits, tests)):
            windows.append(WindowResult((tr[0].date, tr[-1].date), (te[0].date, te[-1].date), best[k], m))
            oos_results.append(res)
            self.progress(f"window {te[0].date}..{te[-1].date}: {m.trades} trades, Sharpe {m.sharpe:.2f}")
        self.registry.add_trials(self.cls.id, len(self.grid))
        return windows, oos_results

    def over_windows_many(self, groups: Sequence[list[RunSpec]]) -> list[Metrics]:
        """Each group is one spec per out-of-sample window, each on a fresh account (like the walk-forward).

        One long continuous test instead would let the drawdown suspension end it early, which
        would make it incomparable with the strategy's own walk-forward result.
        """
        flat = [sp for g in groups for sp in g]
        results = self.run_many(flat)
        out, i = [], 0
        for g in groups:
            chunk = [r for r, _ in results[i:i + len(g)]]
            i += len(g)
            out.append(compute(combine(chunk, self.equity0), self.equity0))
        return out

    def random_baseline(self, windows: Sequence[WindowResult], oos_results: Sequence[BacktestResult]) -> np.ndarray:
        entry_start = self.limits.entries_start_after_open_min
        entry_end = 390 - self.limits.entries_stop_before_close_min
        groups = []
        for k in range(self.cfg.random_samples):
            seed = self.cfg.seed + k
            group = []
            for i, w in enumerate(windows):
                sessions = self.calendar.between(*w.test)
                sched = make_schedule(oos_results[i].trades, sessions, (entry_start, entry_end), seed * 1000 + i)
                group.append(self.spec({}, w.test[0], w.test[1], kind="random-baseline", seed=seed, schedule=sched))
            groups.append(group)
        return np.asarray([m.sharpe for m in self.over_windows_many(groups)])

    def shifted_values(self, name: str, value: Any) -> list[tuple[float, Any]]:
        """Values for the robustness check: +-param_shift, kept inside the strategy's bounds.

        The type follows the strategy's default (so target_r=1 from the command line still moves
        to 0.8 and 1.2), whole-number parameters move by at least 1, and a shift that the bounds
        clip back to the original value is skipped.
        """
        default = self.cls.default_params().get(name, value)
        if isinstance(default, bool) or not isinstance(default, (int, float)) or value == 0:
            return []
        lo, hi = self.cls.param_bounds().get(name, (-math.inf, math.inf))
        out = []
        for factor in (1 - self.cfg.param_shift, 1 + self.cfg.param_shift):
            if isinstance(default, int):
                shifted = round(value * factor)
                if shifted == value:
                    shifted = value + (1 if factor > 1 else -1)
            else:
                shifted = float(value) * factor
            shifted = min(max(shifted, lo), hi)
            if shifted != value:
                out.append((factor, shifted))
        return out

    def parameter_robustness(self, windows: Sequence[WindowResult]) -> list[tuple[str, Any, float]]:
        names = sorted({n for w in windows for n in {**self.cls.default_params(), **w.params}})
        labels, groups = [], []
        for name in names:
            ref = {**self.cls.default_params(), **windows[-1].params}[name]
            for factor, _ in self.shifted_values(name, ref):
                group = []
                for w in windows:
                    params = {**self.cls.default_params(), **w.params}
                    moved = dict(self.shifted_values(name, params[name])).get(factor, params[name])
                    group.append(self.spec({**w.params, name: moved}, w.test[0], w.test[1], kind="param-shift"))
                labels.append((name, factor))
                groups.append(group)
        return [(n, f, m.total_return) for (n, f), m in zip(labels, self.over_windows_many(groups))]

    # ------------------------------------------------------------------ the full validation
    def run(self, start: dt.date, end: dt.date, *, open_holdout: bool = False) -> ValidationReport:
        try:
            return self._run(start, end, open_holdout=open_holdout)
        finally:
            self.close()

    def _run(self, start: dt.date, end: dt.date, *, open_holdout: bool = False) -> ValidationReport:
        sessions = self.calendar.between(start, end)
        dev, holdout = split_holdout(sessions, self.cfg.holdout_months)
        windows, oos_results = self.walk_forward(dev)
        oos = combine(oos_results, self.equity0)
        oos_m = compute(oos, self.equity0)
        report = ValidationReport(self.cls.id, self.cls.version, windows, oos_m)
        cfg, gates = self.cfg, report.gates

        if not windows:
            report.notes.append("not enough history for a single walk-forward window")
            gates.append(Gate("walk-forward", False, 0, "at least one window"))
            return report

        positive = sum(1 for w in windows if w.metrics.expectancy_usd > 0 and w.metrics.trades > 0)
        share = positive / len(windows)
        gates.append(Gate("walk-forward windows with positive net expectancy", share >= cfg.min_positive_window_share,
                          f"{positive}/{len(windows)}", f">= {cfg.min_positive_window_share:.0%}"))
        gates.append(Gate("out-of-sample trades", oos_m.trades >= cfg.min_oos_trades, oos_m.trades, f">= {cfg.min_oos_trades}"))

        all_sharpes = [w.metrics.sharpe_per_period for w in windows]
        trials = max(self.registry.trials(self.cls.id), 1)
        sr_var = float(np.var(all_sharpes, ddof=1)) if len(all_sharpes) > 1 else 0.0
        dsr = deflated_sharpe(oos_m.sharpe_per_period, oos_m.sessions, oos_m.skew, oos_m.kurtosis, trials, sr_var)
        gates.append(Gate("deflated Sharpe ratio", dsr >= cfg.dsr_confidence, round(dsr, 3),
                          f">= {cfg.dsr_confidence} ({trials} trials)"))

        min_samples = math.ceil(1 / cfg.random_p_max) * 5 - 1  # 99 at p < 0.05: the smallest p-value must be well below the bar
        if oos.trades and cfg.random_samples > 0:
            self.progress("random-entry baseline")
            samples = self.random_baseline(windows, oos_results)
            p = bootstrap_p_value(oos_m.sharpe, samples)
            enough = cfg.random_samples >= min_samples
            value = round(p, 4) if enough else f"{p:.4f} from only {cfg.random_samples} samples (need {min_samples})"
            gates.append(Gate("beats random entry (p-value)", p < cfg.random_p_max and enough, value, f"< {cfg.random_p_max}"))
        else:
            gates.append(Gate("beats random entry (p-value)", False, "no trades", f"< {cfg.random_p_max}"))

        chosen = windows[-1].params
        self.progress("cost stress")
        stressed = self.over_windows_many([[self.spec(w.params, w.test[0], w.test[1], cost_mult=cfg.cost_stress,
                                                      kind="cost-stress") for w in windows]])[0]
        gates.append(Gate(f"profitable at {cfg.cost_stress:g}x costs", stressed.total_return > 0,
                          f"{stressed.total_return:.2%}", "> 0"))

        self.progress("parameter robustness")
        shifts = self.parameter_robustness(windows)
        worst = min(shifts, key=lambda x: x[2], default=None)
        gates.append(Gate(f"profitable with every parameter moved {cfg.param_shift:.0%}",
                          worst is not None and worst[2] > 0,
                          "no parameters to move" if worst is None else f"worst {worst[2]:.2%} ({worst[0]} x{worst[1]:g})", "> 0"))
        report.notes.append("parameters moved: " + (", ".join(sorted({n for n, _, _ in shifts})) or "none"))

        if open_holdout and holdout:
            self.registry.open_holdout(self.cls.id, self.cls.version)
            _, hm = self.backtest(chosen, holdout[0].date, holdout[-1].date, kind="holdout")
            report.holdout = hm
            gates.append(Gate("holdout Sharpe", hm.sharpe > cfg.holdout_min_sharpe and hm.expectancy_usd > 0,
                              round(hm.sharpe, 2), f"> {cfg.holdout_min_sharpe} and positive expectancy"))
            dd_cap = self.limits.max_drawdown_pct * cfg.max_dd_share_of_limit
            gates.append(Gate("holdout max drawdown", hm.max_drawdown <= dd_cap, f"{hm.max_drawdown:.2%}", f"<= {dd_cap:.2%}"))
        else:
            report.notes.append("holdout not opened: run with open_holdout once every other gate passes")
        gates.append(Gate("paper shadow (20 sessions, no orders)", None, "pending", "matches backtest range"))
        return report


def render_markdown(report: ValidationReport) -> str:
    lines = [f"# Validation: {report.strategy_id} v{report.strategy_version}", "",
             f"Verdict: **{'PASS' if report.passed else 'NOT PROMOTED'}**", "", "| Gate | Result | Value | Threshold |",
             "| --- | --- | --- | --- |"]
    for g in report.gates:
        res = "pending" if g.passed is None else ("pass" if g.passed else "FAIL")
        lines.append(f"| {g.name} | {res} | {g.value} | {g.threshold} |")
    m = report.oos
    lines += ["", "## Out-of-sample (walk-forward) performance", "",
              f"Sessions {m.sessions}, trades {m.trades}, total return {m.total_return:.2%}, Sharpe {m.sharpe:.2f}, "
              f"max drawdown {m.max_drawdown:.2%}, win rate {m.win_rate:.1%}, profit factor {m.profit_factor:.2f}, "
              f"average R {m.avg_r:.2f}.", "", "| Test window | Params | Trades | Return | Sharpe |", "| --- | --- | --- | --- | --- |"]
    for w in report.windows:
        lines.append(f"| {w.test[0]} to {w.test[1]} | {w.params or 'defaults'} | {w.metrics.trades} | "
                     f"{w.metrics.total_return:.2%} | {w.metrics.sharpe:.2f} |")
    if report.notes:
        lines += ["", "## Notes", ""] + [f"- {n}" for n in report.notes]
    return "\n".join(lines) + "\n"
