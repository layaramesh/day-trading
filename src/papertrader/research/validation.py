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

    # ------------------------------------------------------------------ building blocks
    def backtest(self, params: dict, start: dt.date, end: dt.date, *, cost_mult: float = 1.0,
                 strategy: Strategy | None = None, kind: str = "backtest", seed: int | None = None) -> tuple[BacktestResult, Metrics]:
        strat = strategy or self.cls(self.symbols, **params)
        bt = Backtester([strat], self.frames, self.calendar, limits=self.limits, costs=self.costs.scaled(cost_mult),
                        starting_equity=self.equity0, asset_classes=self.asset_classes)
        res = bt.run(start, end)
        m = compute(res, self.equity0)
        self.registry.record(kind=kind, strategy_id=strat.id, strategy_version=strat.version, params=strat.params,
                             symbols=self.symbols, data_hash=self.data_hash, start=start, end=end, metrics=m.as_dict(),
                             cost_multiplier=cost_mult, seed=seed)
        return res, m

    def walk_forward(self, sessions: Sequence[Session]) -> tuple[list[WindowResult], list[BacktestResult]]:
        windows, oos_results = [], []
        for train, test in walk_forward_windows(sessions, self.cfg.wf_train_sessions, self.cfg.wf_test_sessions):
            best, best_score = self.grid[0], -math.inf
            if len(self.grid) > 1:
                for params in self.grid:
                    _, m = self.backtest(params, train[0].date, train[-1].date, kind="wf-train")
                    score = m.sharpe if m.trades else -math.inf
                    if score > best_score:
                        best, best_score = params, score
            res, m = self.backtest(best, test[0].date, test[-1].date, kind="wf-test")
            windows.append(WindowResult((train[0].date, train[-1].date), (test[0].date, test[-1].date), best, m))
            oos_results.append(res)
            self.progress(f"window {test[0].date}..{test[-1].date}: {m.trades} trades, Sharpe {m.sharpe:.2f}")
        self.registry.add_trials(self.cls.id, len(self.grid))
        return windows, oos_results

    def random_baseline(self, trades, sessions: Sequence[Session]) -> np.ndarray:
        entry_start = self.limits.entries_start_after_open_min
        entry_end = 390 - self.limits.entries_stop_before_close_min
        sharpes = []
        for k in range(self.cfg.random_samples):
            seed = self.cfg.seed + k
            sched = make_schedule(trades, list(sessions), (entry_start, entry_end), seed)
            _, m = self.backtest({}, sessions[0].date, sessions[-1].date, strategy=RandomEntry(self.symbols, sched),
                                 kind="random-baseline", seed=seed)
            sharpes.append(m.sharpe)
        return np.asarray(sharpes)

    def parameter_robustness(self, params: dict, start: dt.date, end: dt.date) -> list[tuple[str, float, float]]:
        out = []
        base = {**self.cls.default_params(), **params}
        for name, value in base.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)) or value == 0:
                continue
            for factor in (1 - self.cfg.param_shift, 1 + self.cfg.param_shift):
                shifted = value * factor
                shifted = max(1, round(shifted)) if isinstance(value, int) else shifted
                _, m = self.backtest({**params, name: shifted}, start, end, kind="param-shift")
                out.append((name, factor, m.total_return))
        return out

    # ------------------------------------------------------------------ the full validation
    def run(self, start: dt.date, end: dt.date, *, open_holdout: bool = False) -> ValidationReport:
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

        oos_start, oos_end = windows[0].test[0], windows[-1].test[1]
        oos_sessions = self.calendar.between(oos_start, oos_end)
        if oos.trades and cfg.random_samples > 0:
            self.progress("random-entry baseline")
            samples = self.random_baseline(oos.trades, oos_sessions)
            p = bootstrap_p_value(oos_m.sharpe, samples)
            gates.append(Gate("beats random entry (p-value)", p < cfg.random_p_max, round(p, 4), f"< {cfg.random_p_max}"))
        else:
            gates.append(Gate("beats random entry (p-value)", False, "no trades", f"< {cfg.random_p_max}"))

        chosen = windows[-1].params
        self.progress("cost stress")
        _, stressed = self.backtest(chosen, oos_start, oos_end, cost_mult=cfg.cost_stress, kind="cost-stress")
        gates.append(Gate(f"profitable at {cfg.cost_stress:g}x costs", stressed.total_return > 0,
                          f"{stressed.total_return:.2%}", "> 0"))

        self.progress("parameter robustness")
        shifts = self.parameter_robustness(chosen, oos_start, oos_end)
        worst = min((r for _, _, r in shifts), default=None)
        gates.append(Gate(f"profitable with every parameter moved {cfg.param_shift:.0%}",
                          worst is not None and worst > 0, None if worst is None else f"worst {worst:.2%}", "> 0"))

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
