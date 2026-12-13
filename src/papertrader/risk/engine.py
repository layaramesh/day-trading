"""Pre-trade risk gate.

Every order from every strategy, in backtests and in paper trading, goes
through ``RiskEngine``. It is deterministic and has no I/O: callers pass in the
account, market and control state, and get back a ``Decision``.

Entries can be refused or sized down. Exits (reducing a long position) are
always allowed, so getting out is never blocked; they are only refused if they
would sell more than is held (that would be a short sale).
"""

from __future__ import annotations

import datetime as dt
import math
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Mapping

from . import limits as L
from .limits import RiskLimits

TICKER = re.compile(r"^[A-Z]{1,5}([.][A-Z]{1,2})?$")
ALLOWED_ASSET_CLASSES = {"stock", "etf"}


class Side(str, Enum):
    BUY = "buy"
    SELL = "sell"


class Action(str, Enum):
    NONE = "none"
    HALT_ENTRIES = "halt_entries"
    FLATTEN_ALL = "flatten_all"
    SUSPEND = "suspend"          # sticky, needs a human reset


@dataclass(frozen=True)
class OrderIntent:
    strategy_id: str
    strategy_version: str
    symbol: str
    side: Side
    qty: int                      # requested; the gate may size it down
    entry_price: float            # strategy's reference entry
    stop_price: float | None
    client_order_id: str
    signal_time: dt.datetime
    take_profit: float | None = None


@dataclass(frozen=True)
class Instrument:
    symbol: str
    asset_class: str              # "stock" | "etf" | anything else is refused
    last_price: float
    last_price_time: dt.datetime
    avg_dollar_volume_20d: float
    tradable: bool = True


@dataclass(frozen=True)
class Position:
    symbol: str
    qty: int
    market_value: float


@dataclass(frozen=True)
class AccountState:
    equity: float
    cash: float
    start_of_day_equity: float
    peak_equity: float
    positions: Mapping[str, Position] = field(default_factory=dict)
    open_entry_symbols: frozenset[str] = frozenset()      # symbols with a working entry order
    submitted_client_ids: frozenset[str] = frozenset()    # every client id ever submitted
    orders_today: int = 0
    entries_today_by_strategy: Mapping[str, int] = field(default_factory=dict)

    @property
    def gross_exposure(self) -> float:
        return sum(abs(p.market_value) for p in self.positions.values())


@dataclass(frozen=True)
class SessionTimes:
    open: dt.datetime
    close: dt.datetime


@dataclass(frozen=True)
class ControlState:
    kill_switch: bool = False
    suspended: bool = False           # drawdown suspension or manual suspension
    paused: bool = False              # operator pause (Herc may set/clear)
    data_healthy: bool = True
    broker_healthy: bool = True


@dataclass(frozen=True)
class Decision:
    approved: bool
    qty: int
    reasons: tuple[str, ...]
    action: Action = Action.NONE

    @staticmethod
    def reject(*reasons: str, action: Action = Action.NONE) -> "Decision":
        return Decision(False, 0, tuple(reasons), action)


STALE_PRICE = dt.timedelta(minutes=2)


class RiskEngine:
    def __init__(self, limits: RiskLimits):
        self.limits = L.validate(limits)

    # ------------------------------------------------------------ account-level checks
    def account_action(self, account: AccountState, control: ControlState, now: dt.datetime,
                       session: SessionTimes | None) -> tuple[Action, tuple[str, ...]]:
        """What the runner must do right now regardless of any new order."""
        lim = self.limits
        if control.kill_switch:
            return Action.FLATTEN_ALL, ("kill switch engaged",)
        if account.peak_equity > 0:
            dd = (account.peak_equity - account.equity) / account.peak_equity
            if dd >= lim.max_drawdown_pct:
                return Action.SUSPEND, (f"drawdown {dd:.2%} reached limit {lim.max_drawdown_pct:.2%}",)
        if account.start_of_day_equity > 0:
            loss = (account.start_of_day_equity - account.equity) / account.start_of_day_equity
            if loss >= lim.daily_loss_flatten_pct:
                return Action.FLATTEN_ALL, (f"daily loss {loss:.2%} reached flatten limit {lim.daily_loss_flatten_pct:.2%}",)
            if loss >= lim.daily_loss_halt_pct:
                return Action.HALT_ENTRIES, (f"daily loss {loss:.2%} reached halt limit {lim.daily_loss_halt_pct:.2%}",)
        if session is not None and account.positions:
            _, _, flat_by = L.session_times(lim, session.open, session.close)
            if now >= flat_by:
                return Action.FLATTEN_ALL, (f"flat-by time {flat_by:%H:%M} reached",)
        return Action.NONE, ()

    # ------------------------------------------------------------ order checks
    def check(self, intent: OrderIntent, account: AccountState, instrument: Instrument | None,
              control: ControlState, now: dt.datetime, session: SessionTimes | None) -> Decision:
        if intent.side == Side.SELL and self._is_exit(intent, account):
            return self._check_exit(intent, account)
        return self._check_entry(intent, account, instrument, control, now, session)

    @staticmethod
    def _is_exit(intent: OrderIntent, account: AccountState) -> bool:
        pos = account.positions.get(intent.symbol)
        return pos is not None and pos.qty > 0

    def _check_exit(self, intent: OrderIntent, account: AccountState) -> Decision:
        held = account.positions[intent.symbol].qty
        if intent.qty <= 0:
            return Decision.reject("exit quantity must be positive")
        if intent.qty > held:
            return Decision.reject(f"exit of {intent.qty} exceeds held {held}: short sales are not allowed")
        return Decision(True, intent.qty, ("exit allowed",))

    def _check_entry(self, intent: OrderIntent, account: AccountState, instrument: Instrument | None,
                     control: ControlState, now: dt.datetime, session: SessionTimes | None) -> Decision:
        lim = self.limits
        reasons: list[str] = []

        # Control state first: any of these blocks every entry.
        if control.kill_switch:
            return Decision.reject("kill switch engaged", action=Action.FLATTEN_ALL)
        if control.suspended:
            return Decision.reject("trading suspended; needs a human reset")
        if control.paused:
            return Decision.reject("trading paused")
        if not control.data_healthy:
            return Decision.reject("market data unhealthy")
        if not control.broker_healthy:
            return Decision.reject("broker connection unhealthy")
        action, why = self.account_action(account, control, now, session)
        if action != Action.NONE:
            return Decision.reject(*why, action=action)

        # Instrument rules (long-only stocks and ETFs).
        if intent.side != Side.BUY:  # phase 1 is long-only (limits.LONG_ONLY)
            return Decision.reject("only long entries are allowed: short sales are not allowed")
        if not TICKER.match(intent.symbol):
            return Decision.reject(f"symbol {intent.symbol!r} is not a plain stock or ETF ticker")
        if instrument is None or instrument.symbol != intent.symbol:
            return Decision.reject("no instrument data for symbol")
        if instrument.asset_class not in ALLOWED_ASSET_CLASSES or not instrument.tradable:
            return Decision.reject(f"asset class {instrument.asset_class!r} or tradability not allowed")
        if now - instrument.last_price_time > STALE_PRICE or instrument.last_price <= 0:
            return Decision.reject("latest price is stale or invalid")
        if instrument.last_price < lim.min_price:
            reasons.append(f"price {instrument.last_price:.2f} below minimum {lim.min_price:.2f}")
        if instrument.avg_dollar_volume_20d < lim.min_avg_dollar_volume:
            reasons.append("average dollar volume below minimum")

        # Session window.
        if session is None:
            reasons.append("market is closed")
        else:
            start, end, _ = L.session_times(lim, session.open, session.close)
            if not (start <= now < end):
                reasons.append(f"outside entry window {start:%H:%M}-{end:%H:%M}")

        # Stop rules. Risk uses the higher of plan entry and latest price, so a stale plan
        # cannot understate the risk.
        entry = max(intent.entry_price, instrument.last_price)
        if intent.stop_price is None:
            reasons.append("a stop-loss is required on every entry")
        elif not (0 < intent.stop_price < entry):
            reasons.append("stop must be below the entry price")
        if intent.take_profit is not None and intent.take_profit <= entry:
            reasons.append("take-profit must be above the entry price")

        # Duplicates and counts.
        if intent.client_order_id in account.submitted_client_ids:
            reasons.append("duplicate client order id")
        if intent.symbol in account.positions or intent.symbol in account.open_entry_symbols:
            reasons.append("already holding or entering this symbol")
        if len(account.positions) + len(account.open_entry_symbols) >= lim.max_positions:
            reasons.append(f"max simultaneous positions ({lim.max_positions}) reached")
        if account.orders_today >= lim.max_orders_per_day:
            reasons.append(f"max orders per day ({lim.max_orders_per_day}) reached")
        if account.entries_today_by_strategy.get(intent.strategy_id, 0) >= lim.max_entries_per_strategy_per_day:
            reasons.append("strategy reached its entries for today")
        if intent.qty <= 0:
            reasons.append("quantity must be positive")

        if reasons:
            return Decision(False, 0, tuple(reasons))

        # Sizing: the smallest of every cap.
        eq = account.equity
        per_share_risk = entry - intent.stop_price  # type: ignore[operator]
        caps = {
            "requested": intent.qty,
            "risk per trade": math.floor(eq * lim.risk_per_trade_pct / per_share_risk),
            "position size": math.floor(eq * lim.max_position_pct / entry),
            "gross exposure": math.floor(max(0.0, eq * lim.max_gross_exposure_pct - account.gross_exposure) / entry),
            "cash (no margin)": math.floor(max(0.0, account.cash) / entry),
        }
        qty = min(caps.values())
        if qty < 1:
            binding = min(caps, key=caps.get)
            return Decision.reject(f"size is zero after the {binding} limit")
        notes = tuple(f"sized down by {name} limit" for name, cap in caps.items() if cap == qty and name != "requested" and qty < intent.qty)
        return Decision(True, qty, ("entry allowed",) + notes)
