"""Turns approved decisions into broker orders, safely.

* Every order is written to the journal BEFORE it is sent, under a deterministic
  client id, so a crash between "decided" and "sent" can never produce a second
  order for the same signal.
* If the broker call fails, we ask the broker whether that client id exists
  (the request may have gone through even though the response was lost).
* Consecutive broker failures are counted; the runner marks the broker
  unhealthy past the configured limit, which blocks new entries.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass

from ..journal.db import DuplicateOrder, Journal
from ..risk.engine import Decision, OrderIntent
from .broker import Broker, BrokerError, BrokerOrder, DuplicateClientOrderId
from .ids import client_order_id


@dataclass
class SubmitResult:
    ok: bool
    client_order_id: str
    broker_order: BrokerOrder | None
    message: str


def _status(order: BrokerOrder) -> str:
    mapping = {"new": "accepted", "accepted": "accepted", "pending_new": "submitted", "partially_filled": "partially_filled",
               "filled": "filled", "canceled": "canceled", "rejected": "rejected", "expired": "expired"}
    return mapping.get(order.status, "accepted")


class OrderManager:
    def __init__(self, broker: Broker, journal: Journal):
        self.broker = broker
        self.journal = journal
        self.consecutive_failures = 0

    def _ok(self) -> None:
        self.consecutive_failures = 0

    def _failed(self) -> None:
        self.consecutive_failures += 1

    def _send(self, cid: str, send) -> SubmitResult:
        try:
            order = send()
        except DuplicateClientOrderId:
            existing = self.broker.order_by_client_id(cid)
            if existing:
                self.journal.update_order(cid, status=_status(existing), broker_order_id=existing.broker_id)
            return SubmitResult(existing is not None, cid, existing, "broker already had this client id")
        except BrokerError as exc:
            self._failed()
            try:
                existing = self.broker.order_by_client_id(cid)
            except BrokerError:
                existing = None
            if existing is not None:  # it went through; only the response was lost
                self.journal.update_order(cid, status=_status(existing), broker_order_id=existing.broker_id)
                return SubmitResult(True, cid, existing, f"recovered after error: {exc}")
            self.journal.update_order(cid, status="rejected")
            self.journal.add_event("warning", "order_failed", f"{cid}: {exc}")
            return SubmitResult(False, cid, None, str(exc))
        self._ok()
        self.journal.update_order(cid, status=_status(order), broker_order_id=order.broker_id)
        return SubmitResult(True, cid, order, "sent")

    def place_entry(self, intent: OrderIntent, decision: Decision, trading_day: dt.date,
                    exit_by: dt.datetime | None = None) -> SubmitResult:
        if not decision.approved or decision.qty < 1:
            raise ValueError("place_entry needs an approved decision")
        cid = intent.client_order_id
        try:
            self.journal.insert_order(client_order_id=cid, strategy_id=intent.strategy_id,
                                      strategy_version=intent.strategy_version, symbol=intent.symbol, side="buy",
                                      qty=decision.qty, order_type="market", trading_day=trading_day,
                                      stop_price=intent.stop_price, take_profit=intent.take_profit, exit_by=exit_by)
        except DuplicateOrder:
            return SubmitResult(False, cid, None, "duplicate: this signal was already ordered")
        return self._send(cid, lambda: self.broker.submit_entry(cid, intent.symbol, decision.qty,
                                                                intent.stop_price, intent.take_profit))

    def exit_position(self, symbol: str, qty: int, reason: str, now: dt.datetime, strategy_id: str = "risk",
                      strategy_version: str = "0") -> SubmitResult:
        cid = client_order_id(strategy_id, strategy_version, symbol, "sell", now, purpose=f"exit-{reason}")
        try:
            self.journal.insert_order(client_order_id=cid, strategy_id=strategy_id, strategy_version=strategy_version,
                                      symbol=symbol, side="sell", qty=qty, order_type="market",
                                      trading_day=now.date())
        except DuplicateOrder:
            return SubmitResult(False, cid, None, "duplicate exit")
        try:
            self.broker.cancel_orders_for(symbol)  # remove bracket legs first so they can't double-sell
        except BrokerError as exc:
            self._failed()
            self.journal.add_event("warning", "cancel_failed", f"{symbol}: {exc}")
        return self._send(cid, lambda: self.broker.submit_exit(cid, symbol, qty))

    def flatten_all(self, reason: str) -> None:
        self.journal.add_event("critical", "flatten_all", f"Closing all positions: {reason}")
        for step in (self.broker.cancel_all, self.broker.close_all_positions):
            try:
                step()
                self._ok()
            except BrokerError as exc:
                self._failed()
                self.journal.add_event("critical", "flatten_failed", f"{step.__name__}: {exc}")
