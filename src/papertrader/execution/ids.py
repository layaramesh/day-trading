"""Deterministic client order ids.

The same signal always produces the same id, so a restart or a retry can never
place the same order twice: the journal's unique index refuses it locally and
Alpaca refuses a repeated ``client_order_id`` on its side.
"""

from __future__ import annotations

import datetime as dt
import hashlib


def client_order_id(strategy_id: str, strategy_version: str, symbol: str, side: str,
                    signal_time: dt.datetime, purpose: str = "entry") -> str:
    if signal_time.tzinfo is None:
        raise ValueError("signal_time must be timezone-aware")
    key = "|".join([strategy_id, strategy_version, symbol.upper(), side.lower(), purpose,
                    signal_time.astimezone(dt.timezone.utc).isoformat()])
    return "pt-" + hashlib.sha256(key.encode()).hexdigest()[:32]
