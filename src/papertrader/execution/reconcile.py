"""Startup and periodic reconciliation between the journal and the broker.

The broker is the source of truth for orders and positions. Differences are
written to the journal; anything we cannot explain (an order or position we
never placed) is a critical alert and suspends trading, because it means
something else is trading this account.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ..journal.db import Journal
from .broker import Broker
from .order_manager import _status


@dataclass
class ReconcileReport:
    updated: list[str] = field(default_factory=list)
    unknown_orders: list[str] = field(default_factory=list)
    unknown_positions: list[str] = field(default_factory=list)
    missing_at_broker: list[str] = field(default_factory=list)

    @property
    def clean(self) -> bool:
        return not (self.unknown_orders or self.unknown_positions)


def reconcile(broker: Broker, journal: Journal) -> ReconcileReport:
    rep = ReconcileReport()
    ours = {r["client_order_id"]: r for r in journal.conn.execute("SELECT * FROM orders")}
    # 1) every order the journal thinks is still working: ask the broker what happened
    for row in journal.open_orders():
        cid = row["client_order_id"]
        b = broker.order_by_client_id(cid)
        if b is None:
            if row["status"] == "intent":
                # decided but never reached the broker (crash before send): safe to drop
                journal.update_order(cid, status="canceled")
                rep.updated.append(f"{cid}: intent never sent, canceled")
            else:
                rep.missing_at_broker.append(cid)
            continue
        new = _status(b)
        if new != row["status"]:
            journal.update_order(cid, status=new, broker_order_id=b.broker_id)
            rep.updated.append(f"{cid}: {row['status']} -> {new}")
    # 2) orders at the broker that we never placed (bracket legs are matched by their parent's client id)
    for o in broker.open_orders():
        if o.client_order_id in ours:
            continue
        if o.parent_client_order_id in ours:
            continue
        rep.unknown_orders.append(f"{o.client_order_id} {o.side} {o.qty} {o.symbol}")
    # 3) positions in symbols we never bought
    bought = {r["symbol"] for r in ours.values() if r["side"] == "buy" and r["status"] in ("filled", "partially_filled", "accepted")}
    for sym in broker.positions():
        if sym not in bought:
            rep.unknown_positions.append(sym)
    if rep.updated:
        journal.add_event("info", "reconciled", "; ".join(rep.updated))
    if not rep.clean:
        journal.add_event("critical", "reconcile_unknown",
                          f"Unknown orders {rep.unknown_orders} or positions {rep.unknown_positions} on the paper account")
    return rep
