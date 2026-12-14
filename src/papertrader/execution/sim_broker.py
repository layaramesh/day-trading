"""In-memory broker for tests and shadow runs, with fault injection."""

from __future__ import annotations

import datetime as dt
import itertools
from dataclasses import dataclass, field, replace

from .broker import (BrokerAccount, BrokerError, BrokerOrder, BrokerPosition, DuplicateClientOrderId, MarketClock)


@dataclass
class _Leg:
    symbol: str
    qty: int
    stop: float
    take_profit: float | None
    parent_cid: str


@dataclass
class SimBroker:
    cash: float = 100_000.0
    account_number: str = "PA-SIM"
    prices: dict[str, float] = field(default_factory=dict)
    now: dt.datetime = field(default_factory=lambda: dt.datetime(2026, 12, 14, 15, 0, tzinfo=dt.timezone.utc))
    market_open: bool = True
    fail_next: int = 0                 # the next N calls raise BrokerError
    lose_response_next: int = 0        # the next N submits succeed at the broker but raise to the caller
    _orders: dict[str, BrokerOrder] = field(default_factory=dict)
    _positions: dict[str, BrokerPosition] = field(default_factory=dict)
    _legs: dict[str, _Leg] = field(default_factory=dict)
    _ids: itertools.count = field(default_factory=lambda: itertools.count(1))
    calls: list[str] = field(default_factory=list)

    # ---------------------------------------------------------------- fault injection
    def _call(self, name: str) -> None:
        self.calls.append(name)
        if self.fail_next > 0:
            self.fail_next -= 1
            raise BrokerError(f"simulated failure in {name}")

    # ---------------------------------------------------------------- reads
    def account(self) -> BrokerAccount:
        self._call("account")
        mv = sum(p.qty * self.prices.get(s, p.avg_entry_price) for s, p in self._positions.items())
        return BrokerAccount(self.account_number, self.cash + mv, self.cash, self.cash, "ACTIVE")

    def positions(self) -> dict[str, BrokerPosition]:
        self._call("positions")
        return {s: replace(p, market_value=p.qty * self.prices.get(s, p.avg_entry_price)) for s, p in self._positions.items()}

    def open_orders(self) -> list[BrokerOrder]:
        self._call("open_orders")
        out = [o for o in self._orders.values() if o.is_open]
        for cid, leg in self._legs.items():  # working stop / take-profit legs, like Alpaca's nested legs
            out.append(BrokerOrder(f"leg-{cid}", f"leg-{cid}", leg.symbol, "sell", leg.qty, 0, None, "held",
                                   "bracket", self.now, cid))
        return out

    def add_foreign_order(self, cid: str, symbol: str, qty: int) -> None:
        """Simulate an order placed by something other than this system."""
        self._orders[cid] = BrokerOrder(f"b{next(self._ids)}", cid, symbol, "buy", qty, 0, None, "new", created_at=self.now)

    def order_by_client_id(self, client_order_id: str) -> BrokerOrder | None:
        self._call("order_by_client_id")
        return self._orders.get(client_order_id)

    def clock(self) -> MarketClock:
        self._call("clock")
        return MarketClock(self.now, self.market_open, self.now, self.now)

    # ---------------------------------------------------------------- writes
    def _fill(self, cid: str, symbol: str, side: str, qty: int) -> BrokerOrder:
        px = self.prices[symbol]
        pos = self._positions.get(symbol)
        if side == "buy":
            self.cash -= px * qty
            if pos:
                total = pos.qty + qty
                self._positions[symbol] = BrokerPosition(symbol, total, (pos.avg_entry_price * pos.qty + px * qty) / total, total * px)
            else:
                self._positions[symbol] = BrokerPosition(symbol, qty, px, qty * px)
        else:
            if not pos or pos.qty < qty:
                raise BrokerError("insufficient qty (short sales are not simulated)")
            self.cash += px * qty
            left = pos.qty - qty
            if left:
                self._positions[symbol] = replace(pos, qty=left, market_value=left * px)
            else:
                del self._positions[symbol]
        order = BrokerOrder(f"b{next(self._ids)}", cid, symbol, side, qty, qty, px, "filled", created_at=self.now)
        self._orders[cid] = order
        return order

    def _submit(self, cid: str) -> None:
        if cid in self._orders:
            raise DuplicateClientOrderId(cid)

    def submit_entry(self, client_order_id, symbol, qty, stop, take_profit):
        self._call("submit_entry")
        self._submit(client_order_id)
        order = replace(self._fill(client_order_id, symbol, "buy", qty), order_class="bracket" if take_profit else "oto")
        self._orders[client_order_id] = order
        self._legs[client_order_id] = _Leg(symbol, qty, stop, take_profit, client_order_id)
        return self._maybe_lose(order)

    def submit_exit(self, client_order_id, symbol, qty):
        self._call("submit_exit")
        self._submit(client_order_id)
        return self._maybe_lose(self._fill(client_order_id, symbol, "sell", qty))

    def _maybe_lose(self, order: BrokerOrder) -> BrokerOrder:
        if self.lose_response_next > 0:
            self.lose_response_next -= 1
            raise BrokerError("connection dropped after the order was accepted")
        return order

    def cancel_orders_for(self, symbol: str) -> None:
        self._call("cancel_orders_for")
        for cid in [c for c, leg in self._legs.items() if leg.symbol == symbol]:
            del self._legs[cid]

    def cancel_all(self) -> None:
        self._call("cancel_all")
        self._legs.clear()

    def close_all_positions(self) -> None:
        self._call("close_all_positions")
        for sym, pos in list(self._positions.items()):
            self._fill(f"close-{sym}-{next(self._ids)}", sym, "sell", pos.qty)

    # ---------------------------------------------------------------- market simulation
    def tick(self, prices: dict[str, float], now: dt.datetime | None = None) -> list[str]:
        """Move prices and trigger stop / take-profit legs. Returns client ids of triggered legs."""
        self.prices.update(prices)
        if now:
            self.now = now
        fired = []
        for cid, leg in list(self._legs.items()):
            px = self.prices.get(leg.symbol)
            if px is None or leg.symbol not in self._positions:
                continue
            if px <= leg.stop or (leg.take_profit is not None and px >= leg.take_profit):
                qty = min(leg.qty, self._positions[leg.symbol].qty)
                self._fill(f"{cid}-leg", leg.symbol, "sell", qty)
                del self._legs[cid]
                fired.append(cid)
        return fired
