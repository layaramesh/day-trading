"""Event-driven intraday backtester.

Timing rules (the look-ahead protections):

* A bar stamped ``t`` is closed at ``t + 1 min``. Strategies run after a bar
  closes and only see bars up to and including it.
* An approved entry fills at the OPEN of the next bar for that symbol, plus
  slippage. It never fills at the signal bar's price.
* Stops and targets are checked on later bars. If one bar touches both, the
  stop is assumed to fill first. A bar that gaps through the stop fills at its
  open.
* Positions are closed from the flat-by time onward, and always by the last bar
  of the session: nothing is held overnight.

Every entry passes through the same ``RiskEngine`` used in paper trading.
"""

from __future__ import annotations

import datetime as dt
import math
from dataclasses import dataclass, field
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from ..data.calendar import MarketCalendar, Session
from ..execution.ids import client_order_id
from ..risk.engine import (AccountState, Action, ControlState, Instrument, OrderIntent, Position, RiskEngine,
                           SessionTimes, Side)
from ..risk.limits import RiskLimits, session_times
from ..strategies.base import OPENING_MINUTES, DailyHistory, DayBars, Signal, Strategy, StrategyContext, opening_cumvol
from .costs import CostModel

MIN = dt.timedelta(minutes=1)
UTC = dt.timezone.utc


@dataclass
class Trade:
    strategy_id: str
    symbol: str
    qty: int
    entry_time: dt.datetime
    entry_price: float
    stop: float
    target: float | None
    exit_time: dt.datetime | None = None
    exit_price: float | None = None
    exit_reason: str = ""
    fees: float = 0.0
    tag: str = ""

    @property
    def pnl(self) -> float:
        return (self.exit_price - self.entry_price) * self.qty - self.fees  # type: ignore[operator]

    @property
    def r_multiple(self) -> float:
        risk = (self.entry_price - self.stop) * self.qty
        return self.pnl / risk if risk > 0 else float("nan")


@dataclass
class _Open:
    trade: Trade
    exit_deadline: int | None  # minute index for a time stop


@dataclass
class _Pending:
    signal: Signal
    qty: int
    strategy_id: str


@dataclass
class BacktestResult:
    trades: list[Trade]
    equity: pd.Series            # equity at each session close, indexed by date
    decisions: list[dict]        # risk decisions (approved and refused)
    events: list[str]
    suspended_on: dt.date | None
    params: dict = field(default_factory=dict)


@dataclass
class _Day:
    minutes: int
    arrays: dict[str, dict[str, np.ndarray]]   # symbol -> column -> array over the minute grid


def _day_arrays(frames: Mapping[str, pd.DataFrame], session: Session) -> _Day:
    open_utc, close_utc = session.open.astimezone(UTC), session.close.astimezone(UTC)
    n = int((close_utc - open_utc) / MIN)
    grid = pd.date_range(open_utc, periods=n, freq="1min")
    out = {}
    for sym, df in frames.items():
        day = df[(df.index >= open_utc) & (df.index < close_utc)].reindex(grid)
        out[sym] = {c: day[c].to_numpy(dtype=float) for c in ("open", "high", "low", "close", "volume")}
    return _Day(n, out)


def _history(cols: dict[str, list]) -> DailyHistory:
    kw = {k: np.asarray(v, dtype=float) for k, v in cols.items() if k != "opening_volume"}
    ov = cols.get("opening_volume") or []
    kw["opening_volume"] = np.asarray(ov, dtype=float).reshape(-1, OPENING_MINUTES)
    return DailyHistory(**kw)


def _readonly(a: np.ndarray) -> np.ndarray:
    v = a.view()
    v.flags.writeable = False
    return v


class Backtester:
    def __init__(self, strategies: Sequence[Strategy], frames: Mapping[str, pd.DataFrame], calendar: MarketCalendar,
                 *, limits: RiskLimits | None = None, costs: CostModel | None = None,
                 starting_equity: float = 100_000.0, asset_classes: Mapping[str, str] | None = None):
        self.strategies = list(strategies)
        self.frames = frames
        self.calendar = calendar
        self.risk = RiskEngine(limits or RiskLimits())
        self.costs = costs or CostModel()
        self.starting_equity = starting_equity
        self.asset_classes = dict(asset_classes or {})

    def asset_class(self, symbol: str) -> str:
        return self.asset_classes.get(symbol, "stock")

    # ------------------------------------------------------------------ main loop
    def run(self, start: dt.date, end: dt.date, *, warmup_sessions: int = 25) -> BacktestResult:
        sessions_all = self.calendar.between(start - dt.timedelta(days=int(warmup_sessions * 1.6) + 10), end)
        trade_sessions = [s for s in sessions_all if s.date >= start]
        warm = [s for s in sessions_all if s.date < start][-warmup_sessions:]

        daily: dict[str, dict[str, list[float]]] = {s: {k: [] for k in ("open", "high", "low", "close", "volume", "dollar_volume", "opening_volume")}
                                                    for s in self.frames}
        for s in warm:
            self._append_daily(daily, _day_arrays(self.frames, s))

        cash = self.starting_equity
        peak = self.starting_equity
        positions: dict[str, _Open] = {}
        trades: list[Trade] = []
        decisions: list[dict] = []
        events: list[str] = []
        equity_by_day: dict[dt.date, float] = {}
        submitted: set[str] = set()
        suspended_on: dt.date | None = None

        for session in trade_sessions:
            if suspended_on is not None:
                break
            day = _day_arrays(self.frames, session)
            hist = {sym: _history(cols) for sym, cols in daily.items()}
            sess_times = SessionTimes(session.open, session.close)
            _, _, flat_by = session_times(self.risk.limits, session.open, session.close)
            open_utc = session.open.astimezone(UTC)
            sod_equity = cash + sum(p.trade.qty * self._last_price(day, sym, 0, p.trade.entry_price) for sym, p in positions.items())
            pending: dict[str, _Pending] = {}
            orders_today = 0
            entries_by_strategy: dict[str, int] = {}
            halted = False
            for strat in self.strategies:
                strat.on_session_start(session)

            for i in range(day.minutes):
                bar_close = (open_utc + (i + 1) * MIN)
                # 1) fill pending entries at this bar's open
                for sym in list(pending):
                    a = day.arrays.get(sym)
                    if a is None or math.isnan(a["open"][i]):
                        continue  # no bar this minute: keep waiting
                    p = pending.pop(sym)
                    px = self.costs.buy_price(a["open"][i], a["high"][i], a["low"][i], self.asset_class(sym))
                    if px <= p.signal.stop or px * p.qty > cash:
                        events.append(f"{session.date} {sym}: entry skipped at fill (price {px:.2f} vs stop/cash)")
                        continue
                    cash -= px * p.qty
                    t = Trade(p.strategy_id, sym, p.qty, open_utc + i * MIN, px, p.signal.stop, p.signal.target, tag=p.signal.tag)
                    deadline = i + p.signal.exit_after_min if p.signal.exit_after_min else None
                    positions[sym] = _Open(t, deadline)
                    trades.append(t)

                # 2) stops, targets and time stops on this bar
                for sym in list(positions):
                    a = day.arrays.get(sym)
                    if a is None or math.isnan(a["open"][i]):
                        continue
                    op = positions[sym]
                    t = op.trade
                    o, h, l = a["open"][i], a["high"][i], a["low"][i]
                    exit_px, reason = None, ""
                    if l <= t.stop:
                        exit_px, reason = self.costs.sell_price(min(o, t.stop), h, l, self.asset_class(sym)), "stop"
                    elif t.target is not None and h > t.target:
                        exit_px, reason = max(o, t.target), "target"   # limit order: no slippage
                    elif op.exit_deadline is not None and i >= op.exit_deadline:
                        exit_px, reason = self.costs.sell_price(o, h, l, self.asset_class(sym)), "time"
                    if exit_px is not None:
                        cash += self._close(t, exit_px, open_utc + i * MIN, reason)
                        del positions[sym]
                        orders_today += 1

                # 3) end of bar: mark to market and account-level actions
                equity = cash + sum(p.trade.qty * self._last_price(day, s, i, p.trade.entry_price) for s, p in positions.items())
                peak = max(peak, equity)
                account = self._account(equity, cash, sod_equity, peak, positions, pending, submitted, orders_today, entries_by_strategy, day, i)
                action, why = self.risk.account_action(account, ControlState(), bar_close, sess_times)
                last_bar = i == day.minutes - 1
                if action != Action.NONE and not halted:
                    events.append(f"{session.date} {bar_close:%H:%M}Z {action.value}: {why[0]}")
                if action in (Action.FLATTEN_ALL, Action.SUSPEND) or bar_close >= flat_by or last_bar:
                    pending.clear()
                    for sym in list(positions):
                        nxt = self._next_bar(day, sym, i + 1)
                        t = positions[sym].trade
                        if nxt is not None and not last_bar:
                            a = day.arrays[sym]
                            px = self.costs.sell_price(a["open"][nxt], a["high"][nxt], a["low"][nxt], self.asset_class(sym))
                            when = open_utc + nxt * MIN
                        else:  # no later bar today: exit at the last known close
                            px = self.costs.sell_price(self._last_price(day, sym, i, t.entry_price), 0, 0, self.asset_class(sym))
                            when = bar_close
                        if action == Action.SUSPEND:
                            reason = "suspended"
                        elif action == Action.FLATTEN_ALL and why and "daily loss" in why[0]:
                            reason = "daily_loss"
                        else:
                            reason = "flat"
                        cash += self._close(t, px, when, reason)
                        del positions[sym]
                        orders_today += 1
                if action == Action.SUSPEND:
                    suspended_on = session.date  # sticky: a human must reset, so the backtest stops here
                    break
                if action in (Action.HALT_ENTRIES, Action.FLATTEN_ALL):
                    halted = True
                if halted or bar_close >= flat_by or last_bar:
                    continue

                # 4) strategies see closed bars only
                ctx = StrategyContext(
                    session=session, now=bar_close, minute=i,
                    _day={s: DayBars(np.arange(i + 1), *(_readonly(a[c][: i + 1]) for c in ("open", "high", "low", "close", "volume")))
                          for s, a in day.arrays.items()},
                    _daily=hist, positions={s: p.trade.qty for s, p in positions.items()})
                for strat in self.strategies:
                    for sig in strat.on_bar(ctx):
                        if sig.symbol not in day.arrays:
                            continue
                        price = day.arrays[sig.symbol]["close"][i]
                        if math.isnan(price):
                            continue
                        cid = client_order_id(strat.id, strat.version, sig.symbol, "buy", bar_close)
                        intent = OrderIntent(strat.id, strat.version, sig.symbol, Side.BUY, 10**9, price, sig.stop,
                                             cid, bar_close, sig.target)
                        account = self._account(equity, cash, sod_equity, peak, positions, pending, submitted, orders_today, entries_by_strategy, day, i)
                        inst = Instrument(sig.symbol, self.asset_class(sig.symbol), price, bar_close,
                                          self._adv(hist.get(sig.symbol)))
                        d = self.risk.check(intent, account, inst, ControlState(), bar_close, sess_times)
                        decisions.append({"time": bar_close, "strategy": strat.id, "symbol": sig.symbol,
                                          "approved": d.approved, "qty": d.qty, "reasons": d.reasons, "tag": sig.tag})
                        if d.approved:
                            pending[sig.symbol] = _Pending(sig, d.qty, strat.id)
                            submitted.add(cid)
                            orders_today += 1
                            entries_by_strategy[strat.id] = entries_by_strategy.get(strat.id, 0) + 1

            equity_by_day[session.date] = cash  # flat at every close
            self._append_daily(daily, day)

        eq = pd.Series(equity_by_day, dtype=float)
        eq.index = pd.to_datetime(eq.index)
        params = {s.id: s.describe() for s in self.strategies}
        return BacktestResult(trades=[t for t in trades if t.exit_time is not None], equity=eq, decisions=decisions,
                              events=events, suspended_on=suspended_on, params=params)

    # ------------------------------------------------------------------ helpers
    def _close(self, t: Trade, px: float, when: dt.datetime, reason: str) -> float:
        fees = self.costs.sell_fees(t.qty, px)
        t.exit_price, t.exit_time, t.exit_reason, t.fees = px, when, reason, t.fees + fees
        return px * t.qty - fees

    @staticmethod
    def _last_price(day: _Day, sym: str, i: int, fallback: float) -> float:
        a = day.arrays.get(sym)
        if a is None:
            return fallback
        closes = a["close"][: i + 1]
        valid = closes[~np.isnan(closes)]
        return float(valid[-1]) if len(valid) else fallback

    @staticmethod
    def _next_bar(day: _Day, sym: str, start: int) -> int | None:
        opens = day.arrays[sym]["open"]
        for j in range(start, day.minutes):
            if not math.isnan(opens[j]):
                return j
        return None

    @staticmethod
    def _adv(h: DailyHistory | None) -> float:
        if h is None or len(h.dollar_volume) < 20:
            return 0.0
        return float(np.mean(h.dollar_volume[-20:]))

    def _account(self, equity, cash, sod, peak, positions, pending, submitted, orders_today, entries, day, i) -> AccountState:
        pos = {s: Position(s, p.trade.qty, p.trade.qty * self._last_price(day, s, i, p.trade.entry_price)) for s, p in positions.items()}
        return AccountState(equity=equity, cash=cash, start_of_day_equity=sod, peak_equity=peak, positions=pos,
                            open_entry_symbols=frozenset(pending), submitted_client_ids=frozenset(submitted),
                            orders_today=orders_today, entries_today_by_strategy=dict(entries))

    @staticmethod
    def _append_daily(daily, day: _Day) -> None:
        for sym, a in day.arrays.items():
            valid = ~np.isnan(a["close"])
            if not valid.any():
                continue
            d = daily[sym]
            d["open"].append(a["open"][valid][0])
            d["high"].append(np.nanmax(a["high"]))
            d["low"].append(np.nanmin(a["low"]))
            d["close"].append(a["close"][valid][-1])
            d["volume"].append(np.nansum(a["volume"]))
            d["dollar_volume"].append(float(np.nansum(a["close"][valid] * a["volume"][valid])))
            d["opening_volume"].append(opening_cumvol(a["volume"]))
