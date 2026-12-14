"""The live paper-trading loop: one deterministic ``tick`` per minute.

Order of work in a tick:
1. Load today's closed bars and feed the data-health monitor.
2. Read the broker (account, positions); count failures for broker health.
3. Snapshot equity; work out start-of-day and peak equity from the journal.
4. Account-level actions from the shared RiskEngine: flatten, halt, suspend.
5. Strategies see closed bars only; each signal goes through the RiskEngine;
   approved entries are sent (or only logged in shadow mode).

All decisions, refusals and actions are written to the journal.
"""

from __future__ import annotations

import datetime as dt
import json
from dataclasses import dataclass

import numpy as np

from ..data.calendar import MarketCalendar
from ..data.health import DataHealthMonitor
from ..execution.broker import Broker, BrokerError
from ..execution.ids import client_order_id
from ..execution.order_manager import OrderManager
from ..execution.reconcile import reconcile
from ..journal.db import Journal
from ..risk.control import Controls
from ..risk.engine import (AccountState, Action, Instrument, OrderIntent, Position, RiskEngine, SessionTimes, Side)
from ..risk.limits import RiskLimits, session_times
from ..strategies.base import DayBars, Strategy, StrategyContext
from .bars import BarSource

MIN = dt.timedelta(minutes=1)


@dataclass
class TickReport:
    now: dt.datetime
    market_open: bool
    data_healthy: bool = True
    broker_healthy: bool = True
    action: str = "none"
    signals: int = 0
    orders_sent: int = 0
    notes: tuple[str, ...] = ()


def _readonly(a):
    v = a.view()
    v.flags.writeable = False
    return v


class Runner:
    def __init__(self, strategies: list[Strategy], broker: Broker, journal: Journal, controls: Controls,
                 calendar: MarketCalendar, bars: BarSource, *, limits: RiskLimits | None = None, shadow: bool = True,
                 asset_classes: dict[str, str] | None = None):
        self.strategies = strategies
        self.broker = broker
        self.journal = journal
        self.controls = controls
        self.calendar = calendar
        self.bars = bars
        self.risk = RiskEngine(limits or RiskLimits())
        self.health = DataHealthMonitor(self.risk.limits)
        self.om = OrderManager(broker, journal)
        self.shadow = shadow
        self.asset_classes = asset_classes or {}
        self.symbols = sorted({s for st in strategies for s in st.symbols})
        self._session_started: dt.date | None = None
        self._seen_bar: dict[str, dt.datetime] = {}

    # ------------------------------------------------------------------ startup
    def startup(self, now: dt.datetime) -> None:
        if hasattr(self.broker, "verify"):
            self.broker.verify()
        rep = reconcile(self.broker, self.journal)
        if not rep.clean:
            self.controls.suspend("reconciliation found orders or positions this system did not place", "runner")
        self.journal.add_event("info", "runner_started", f"shadow={self.shadow} strategies={[s.id for s in self.strategies]}", ts=now)

    # ------------------------------------------------------------------ helpers
    def _equity_marks(self, today: dt.date, equity: float) -> tuple[float, float]:
        key = f"sod:{today.isoformat()}"
        row = self.journal.get_control(key)
        if row is None:
            self.journal.set_control(key, repr(equity), reason="start-of-day equity", set_by="runner")
            sod = equity
        else:
            sod = float(row["value"])
        peak = max(self.journal.peak_equity() or equity, equity)
        return sod, peak

    def _counts(self, today: dt.date) -> tuple[int, dict[str, int], frozenset[str]]:
        rows = [r for r in self.journal.orders_on(today) if r["status"] != "rejected"]
        entries: dict[str, int] = {}
        for r in rows:
            if r["side"] == "buy":
                entries[r["strategy_id"]] = entries.get(r["strategy_id"], 0) + 1
        working = frozenset(r["symbol"] for r in self.journal.open_orders() if r["side"] == "buy")
        return len(rows), entries, working

    # ------------------------------------------------------------------ one minute
    def tick(self, now: dt.datetime) -> TickReport:
        session = self.calendar.session(now.astimezone(self.calendar.sessions[0].open.tzinfo).date()) if self.calendar.sessions else None
        if session is None or not (session.open <= now <= session.close + 5 * MIN):
            return TickReport(now, False)
        if self._session_started != session.date:
            for s in self.strategies:
                s.on_session_start(session)
            self._session_started = session.date
            self._seen_bar = {}

        notes: list[str] = []
        self.journal.set_control("heartbeat", now.isoformat(), reason=f"shadow={self.shadow}", set_by="runner")
        if now.minute % 5 == 0:
            try:
                rep = reconcile(self.broker, self.journal)
                if not rep.clean:
                    self.controls.suspend("reconciliation found orders or positions this system did not place", "runner")
            except BrokerError as exc:
                self.om._failed()
                notes.append(f"reconcile failed: {exc}")
        # 1) data
        today_bars = self.bars.today(self.symbols, session, now)
        for sym, df in today_bars.items():
            last = self._seen_bar.get(sym)
            new = df if last is None else df[df.index > last]
            for ts, r in new.iterrows():
                notes.extend(self.health.observe_bar(sym, ts.to_pydatetime(), open_=r["open"], high=r["high"],
                                                     low=r["low"], close=r["close"], volume=r["volume"]))
            if len(df):
                self._seen_bar[sym] = df.index[-1]
        health = self.health.evaluate(now, session_open=session.open, symbols=self.symbols)
        notes.extend(health.problems)

        # 2) broker
        try:
            acct = self.broker.account()
            positions = self.broker.positions()
            self.om._ok()
        except BrokerError as exc:
            self.om._failed()
            self.journal.add_event("warning", "broker_error", str(exc), ts=now)
            return TickReport(now, True, health.healthy, False, notes=tuple(notes + [str(exc)]))
        broker_ok = self.om.consecutive_failures < self.risk.limits.max_consecutive_broker_failures

        # 3) equity
        sod, peak = self._equity_marks(session.date, acct.equity)
        gross = sum(abs(p.market_value) for p in positions.values())
        self.journal.snapshot_equity(now, acct.equity, acct.cash, gross)
        orders_today, entries, working = self._counts(session.date)
        account = AccountState(equity=acct.equity, cash=acct.cash, start_of_day_equity=sod, peak_equity=peak,
                               positions={s: Position(s, p.qty, p.market_value) for s, p in positions.items()},
                               open_entry_symbols=working, submitted_client_ids=self.journal.client_ids(),
                               orders_today=orders_today, entries_today_by_strategy=entries)
        control = self.controls.snapshot(data_healthy=health.healthy, broker_healthy=broker_ok)
        times = SessionTimes(session.open, session.close)

        # 4) account-level actions
        action, why = self.risk.account_action(account, control, now, times)
        if action in (Action.FLATTEN_ALL, Action.SUSPEND) and positions:
            self.journal.record_decision("action", ts=now, approved=True, reasons=why, payload={"action": action.value})
            if not self.shadow:
                self.om.flatten_all(why[0])
        if action == Action.SUSPEND and not control.suspended:
            self.controls.suspend(why[0], "runner")
        if action != Action.NONE:
            return TickReport(now, True, health.healthy, broker_ok, action.value, notes=tuple(notes + list(why)))

        # 5) time stops (strategy-requested exits), before any new entries
        pending_sells = {r["symbol"] for r in self.journal.open_orders() if r["side"] == "sell"}
        for row in self.journal.due_time_stops(session.date, now):
            pos = positions.get(row["symbol"])
            if pos is None or pos.qty <= 0 or row["symbol"] in pending_sells:
                continue
            self.journal.record_decision("time_stop", ts=now, strategy_id=row["strategy_id"],
                                         strategy_version=row["strategy_version"], symbol=row["symbol"], approved=True,
                                         reasons=[f"time stop at {row['exit_by']}"], payload={"qty": pos.qty})
            if not self.shadow:
                self.om.exit_position(row["symbol"], pos.qty, "time", now, row["strategy_id"], row["strategy_version"])
            notes.append(f"time stop: {row['symbol']}")

        # 6) strategies
        _, end, _ = session_times(self.risk.limits, session.open, session.close)
        if now >= end:
            return TickReport(now, True, health.healthy, broker_ok, notes=tuple(notes))
        minute = int((now - session.open) / MIN) - 1
        if minute < 0:
            return TickReport(now, True, health.healthy, broker_ok, notes=tuple(notes))
        grid = [session.open + k * MIN for k in range(minute + 1)]
        day = {}
        for sym, df in today_bars.items():
            g = df.reindex([t.astimezone(dt.timezone.utc) for t in grid])
            day[sym] = DayBars(np.arange(minute + 1), *(_readonly(g[c].to_numpy(dtype=float)) for c in ("open", "high", "low", "close", "volume")))
        daily = self.bars.daily(self.symbols, session.date)
        ctx = StrategyContext(session=session, now=now, minute=minute, _day=day, _daily=daily,
                              positions={s: p.qty for s, p in positions.items()})
        signals = sent = 0
        for strat in self.strategies:
            for sig in strat.on_bar(ctx):
                signals += 1
                d_bars = day.get(sig.symbol)
                price = d_bars.last_close() if d_bars is not None else float("nan")
                if not price == price:
                    continue
                cid = client_order_id(strat.id, strat.version, sig.symbol, "buy", now)
                intent = OrderIntent(strat.id, strat.version, sig.symbol, Side.BUY, 10**9, price, sig.stop, cid, now, sig.target)
                hist = daily.get(sig.symbol)
                adv = float(np.mean(hist.dollar_volume[-20:])) if hist is not None and len(hist.dollar_volume) >= 20 else 0.0
                last_t = self._seen_bar.get(sig.symbol)
                inst = Instrument(sig.symbol, self.asset_classes.get(sig.symbol, "stock"), price,
                                  (last_t.to_pydatetime() + MIN) if last_t is not None else now, adv)
                d = self.risk.check(intent, account, inst, control, now, times)
                self.journal.record_decision("risk", ts=now, strategy_id=strat.id, strategy_version=strat.version,
                                             symbol=sig.symbol, approved=d.approved, reasons=d.reasons,
                                             payload={"qty": d.qty, "stop": sig.stop, "target": sig.target,
                                                      "price": price, "tag": sig.tag, "shadow": self.shadow})
                if d.approved and not self.shadow:
                    # the entry fills at the next bar; the backtester counts the time stop from that bar
                    exit_by = now + (sig.exit_after_min + 1) * MIN if sig.exit_after_min else None
                    res = self.om.place_entry(intent, d, session.date, exit_by=exit_by)
                    sent += int(res.ok)
        return TickReport(now, True, health.healthy, broker_ok, signals=signals, orders_sent=sent, notes=tuple(notes))
