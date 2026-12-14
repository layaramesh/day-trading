"""Persistent trade journal, decision log, alert outbox and control state (SQLite, WAL)."""

from __future__ import annotations

import datetime as dt
import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

SCHEMA_VERSION = 1

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS decisions (
    id INTEGER PRIMARY KEY,
    ts TEXT NOT NULL,
    kind TEXT NOT NULL,              -- signal | risk | action | time_stop | note
    strategy_id TEXT, strategy_version TEXT, symbol TEXT,
    approved INTEGER,
    reasons TEXT NOT NULL DEFAULT '[]',
    payload TEXT NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS decisions_ts ON decisions(ts);
CREATE TABLE IF NOT EXISTS orders (
    client_order_id TEXT PRIMARY KEY,
    broker_order_id TEXT UNIQUE,
    strategy_id TEXT NOT NULL, strategy_version TEXT NOT NULL,
    symbol TEXT NOT NULL, side TEXT NOT NULL, qty INTEGER NOT NULL CHECK (qty > 0),
    order_type TEXT NOT NULL, limit_price REAL, stop_price REAL, take_profit REAL,
    exit_by TEXT,                    -- time stop for an entry (ISO time), NULL = none
    status TEXT NOT NULL,            -- intent | submitted | accepted | partially_filled | filled | canceled | rejected | expired
    created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
    trading_day TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS orders_day ON orders(trading_day);
CREATE TABLE IF NOT EXISTS fills (
    id INTEGER PRIMARY KEY,
    client_order_id TEXT NOT NULL REFERENCES orders(client_order_id),
    broker_fill_id TEXT UNIQUE,
    ts TEXT NOT NULL, symbol TEXT NOT NULL, side TEXT NOT NULL,
    qty INTEGER NOT NULL CHECK (qty > 0), price REAL NOT NULL CHECK (price > 0), fees REAL NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS equity_snapshots (
    ts TEXT PRIMARY KEY, equity REAL NOT NULL, cash REAL NOT NULL, gross_exposure REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY,
    ts TEXT NOT NULL, level TEXT NOT NULL CHECK (level IN ('info','warning','critical')),
    code TEXT NOT NULL, message TEXT NOT NULL, payload TEXT NOT NULL DEFAULT '{}'
);
CREATE TABLE IF NOT EXISTS control (
    key TEXT PRIMARY KEY, value TEXT NOT NULL, reason TEXT, set_by TEXT, updated_at TEXT NOT NULL
);
"""

ORDER_STATUSES = {"intent", "submitted", "accepted", "partially_filled", "filled", "canceled", "rejected", "expired"}


class DuplicateOrder(Exception):
    pass


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def _iso(ts: dt.datetime) -> str:
    if ts.tzinfo is None:
        raise ValueError("timestamps must be timezone-aware")
    return ts.astimezone(dt.timezone.utc).isoformat()


class Journal:
    def __init__(self, path: str | Path):
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.path, isolation_level=None, timeout=10)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA synchronous=FULL")
        self.conn.execute("PRAGMA foreign_keys=ON")
        self.conn.executescript(SCHEMA)
        cols = {r[1] for r in self.conn.execute("PRAGMA table_info(orders)")}
        if "exit_by" not in cols:  # journals created before time stops existed
            self.conn.execute("ALTER TABLE orders ADD COLUMN exit_by TEXT")
        self.conn.execute("INSERT OR IGNORE INTO meta VALUES ('schema_version', ?)", (str(SCHEMA_VERSION),))

    def close(self) -> None:
        self.conn.close()

    @contextmanager
    def tx(self) -> Iterator[sqlite3.Connection]:
        self.conn.execute("BEGIN IMMEDIATE")
        try:
            yield self.conn
        except BaseException:
            self.conn.execute("ROLLBACK")
            raise
        self.conn.execute("COMMIT")

    # ---------------------------------------------------------------- decisions
    def record_decision(self, kind: str, *, ts: dt.datetime, strategy_id: str | None = None,
                        strategy_version: str | None = None, symbol: str | None = None,
                        approved: bool | None = None, reasons: tuple[str, ...] | list[str] = (),
                        payload: dict[str, Any] | None = None) -> int:
        cur = self.conn.execute(
            "INSERT INTO decisions (ts, kind, strategy_id, strategy_version, symbol, approved, reasons, payload)"
            " VALUES (?,?,?,?,?,?,?,?)",
            (_iso(ts), kind, strategy_id, strategy_version, symbol,
             None if approved is None else int(approved), json.dumps(list(reasons)),
             json.dumps(payload or {}, default=str, sort_keys=True)))
        return int(cur.lastrowid)

    # ---------------------------------------------------------------- orders
    def insert_order(self, *, client_order_id: str, strategy_id: str, strategy_version: str, symbol: str,
                     side: str, qty: int, order_type: str, trading_day: dt.date,
                     limit_price: float | None = None, stop_price: float | None = None,
                     take_profit: float | None = None, status: str = "intent",
                     exit_by: dt.datetime | None = None) -> None:
        """Record an order BEFORE it is sent. A repeated client id raises DuplicateOrder."""
        if status not in ORDER_STATUSES:
            raise ValueError(status)
        now = _now()
        try:
            self.conn.execute(
                "INSERT INTO orders (client_order_id, strategy_id, strategy_version, symbol, side, qty, order_type,"
                " limit_price, stop_price, take_profit, status, created_at, updated_at, trading_day, exit_by)"
                " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (client_order_id, strategy_id, strategy_version, symbol, side, qty, order_type,
                 limit_price, stop_price, take_profit, status, now, now, trading_day.isoformat(),
                 exit_by.isoformat() if exit_by else None))
        except sqlite3.IntegrityError as exc:
            if "orders.client_order_id" in str(exc) or "UNIQUE" in str(exc):
                raise DuplicateOrder(client_order_id) from exc
            raise

    def update_order(self, client_order_id: str, *, status: str, broker_order_id: str | None = None) -> None:
        if status not in ORDER_STATUSES:
            raise ValueError(status)
        cur = self.conn.execute(
            "UPDATE orders SET status=?, broker_order_id=COALESCE(?, broker_order_id), updated_at=? WHERE client_order_id=?",
            (status, broker_order_id, _now(), client_order_id))
        if cur.rowcount != 1:
            raise KeyError(client_order_id)

    def order(self, client_order_id: str) -> sqlite3.Row | None:
        return self.conn.execute("SELECT * FROM orders WHERE client_order_id=?", (client_order_id,)).fetchone()

    def client_ids(self) -> frozenset[str]:
        return frozenset(r[0] for r in self.conn.execute("SELECT client_order_id FROM orders"))

    def orders_on(self, day: dt.date) -> list[sqlite3.Row]:
        return self.conn.execute("SELECT * FROM orders WHERE trading_day=? ORDER BY created_at", (day.isoformat(),)).fetchall()

    def due_time_stops(self, day: dt.date, now: dt.datetime) -> list[sqlite3.Row]:
        """Today's sent buy orders whose time stop has passed (latest per symbol)."""
        rows = self.conn.execute(
            "SELECT * FROM orders WHERE side='buy' AND trading_day=? AND exit_by IS NOT NULL"
            " AND status NOT IN ('intent','rejected','canceled','expired') ORDER BY created_at", (day.isoformat(),)).fetchall()
        latest = {r["symbol"]: r for r in rows}
        return [r for r in latest.values() if dt.datetime.fromisoformat(r["exit_by"]) <= now]

    def open_orders(self) -> list[sqlite3.Row]:
        return self.conn.execute(
            "SELECT * FROM orders WHERE status IN ('intent','submitted','accepted','partially_filled')").fetchall()

    def add_fill(self, *, client_order_id: str, ts: dt.datetime, symbol: str, side: str, qty: int, price: float,
                 fees: float = 0.0, broker_fill_id: str | None = None) -> bool:
        """Returns False if this broker fill was already recorded (replays are harmless)."""
        try:
            self.conn.execute(
                "INSERT INTO fills (client_order_id, broker_fill_id, ts, symbol, side, qty, price, fees)"
                " VALUES (?,?,?,?,?,?,?,?)",
                (client_order_id, broker_fill_id, _iso(ts), symbol, side, qty, price, fees))
            return True
        except sqlite3.IntegrityError as exc:
            if broker_fill_id is not None and "broker_fill_id" in str(exc):
                return False
            raise

    # ---------------------------------------------------------------- equity
    def snapshot_equity(self, ts: dt.datetime, equity: float, cash: float, gross_exposure: float) -> None:
        self.conn.execute("INSERT OR REPLACE INTO equity_snapshots VALUES (?,?,?,?)",
                          (_iso(ts), equity, cash, gross_exposure))

    def peak_equity(self) -> float | None:
        row = self.conn.execute("SELECT MAX(equity) FROM equity_snapshots").fetchone()
        return row[0]

    # ---------------------------------------------------------------- alerts outbox
    def add_event(self, level: str, code: str, message: str, *, ts: dt.datetime | None = None,
                  payload: dict[str, Any] | None = None) -> int:
        cur = self.conn.execute("INSERT INTO events (ts, level, code, message, payload) VALUES (?,?,?,?,?)",
                                (_iso(ts) if ts else _now(), level, code, message,
                                 json.dumps(payload or {}, default=str, sort_keys=True)))
        return int(cur.lastrowid)

    def events_after(self, last_id: int = 0, limit: int = 200) -> list[sqlite3.Row]:
        return self.conn.execute("SELECT * FROM events WHERE id > ? ORDER BY id LIMIT ?", (last_id, limit)).fetchall()

    # ---------------------------------------------------------------- control state
    def set_control(self, key: str, value: str, *, reason: str = "", set_by: str = "system") -> None:
        self.conn.execute("INSERT OR REPLACE INTO control VALUES (?,?,?,?,?)", (key, value, reason, set_by, _now()))

    def get_control(self, key: str) -> sqlite3.Row | None:
        return self.conn.execute("SELECT * FROM control WHERE key=?", (key,)).fetchone()
