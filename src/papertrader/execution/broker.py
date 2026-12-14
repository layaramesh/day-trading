"""Broker interface used by the order manager and the runner.

Two implementations: ``SimBroker`` (in-memory, with fault injection, for tests
and shadow runs) and ``AlpacaPaperBroker`` (paper endpoint only).
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from typing import Protocol

OPEN_STATUSES = {"new", "accepted", "pending_new", "partially_filled", "held", "accepted_for_bidding", "pending_replace"}


class BrokerError(RuntimeError):
    """Any failure talking to the broker (network, rejection, rate limit)."""


class DuplicateClientOrderId(BrokerError):
    pass


@dataclass(frozen=True)
class BrokerAccount:
    account_number: str
    equity: float
    cash: float
    buying_power: float
    status: str
    trading_blocked: bool = False


@dataclass(frozen=True)
class BrokerPosition:
    symbol: str
    qty: int
    avg_entry_price: float
    market_value: float


@dataclass(frozen=True)
class BrokerOrder:
    broker_id: str
    client_order_id: str
    symbol: str
    side: str
    qty: int
    filled_qty: int
    filled_avg_price: float | None
    status: str
    order_class: str = "simple"
    created_at: dt.datetime | None = None
    parent_client_order_id: str | None = None   # set on bracket / OTO legs

    @property
    def is_open(self) -> bool:
        return self.status in OPEN_STATUSES


@dataclass(frozen=True)
class MarketClock:
    timestamp: dt.datetime
    is_open: bool
    next_open: dt.datetime
    next_close: dt.datetime


class Broker(Protocol):
    def account(self) -> BrokerAccount: ...
    def positions(self) -> dict[str, BrokerPosition]: ...
    def open_orders(self) -> list[BrokerOrder]: ...
    def order_by_client_id(self, client_order_id: str) -> BrokerOrder | None: ...
    def submit_entry(self, client_order_id: str, symbol: str, qty: int, stop: float, take_profit: float | None) -> BrokerOrder: ...
    def submit_exit(self, client_order_id: str, symbol: str, qty: int) -> BrokerOrder: ...
    def cancel_orders_for(self, symbol: str) -> None: ...
    def cancel_all(self) -> None: ...
    def close_all_positions(self) -> None: ...
    def clock(self) -> MarketClock: ...
