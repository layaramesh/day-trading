"""Deterministic synthetic minute bars for tests."""

import datetime as dt

import numpy as np
import pandas as pd

from papertrader.data.calendar import MarketCalendar

UTC = dt.timezone.utc


def calendar(start=dt.date(2025, 1, 6), end=dt.date(2025, 6, 27)):
    return MarketCalendar.weekdays(start, end)


def random_walk(cal, symbols=("AAA",), seed=1, vol=0.0008, price=100.0, volume=100_000.0):
    rng = np.random.default_rng(seed)
    frames = {}
    for sym in symbols:
        idx, rows, p = [], [], price
        for s in cal.sessions:
            start = s.open.astimezone(UTC)
            n = int((s.close - s.open) / dt.timedelta(minutes=1))
            rets = rng.normal(0, vol, n)
            for k in range(n):
                o = p
                c = o * (1 + rets[k])
                wig = abs(rng.normal(0, vol / 2)) * o
                rows.append((o, max(o, c) + wig, min(o, c) - wig, c, volume))
                idx.append(start + dt.timedelta(minutes=k))
                p = c
        frames[sym] = pd.DataFrame(rows, columns=["open", "high", "low", "close", "volume"],
                                   index=pd.DatetimeIndex(idx, tz=UTC))
    return frames


def scripted_day(session, closes, symbol="AAA", volume=100_000.0, highs=None, lows=None, opens=None):
    """One session of bars from explicit prices (lists of length n_minutes)."""
    start = session.open.astimezone(UTC)
    n = len(closes)
    opens = opens or [closes[0]] + list(closes[:-1])
    highs = highs or [max(o, c) for o, c in zip(opens, closes)]
    lows = lows or [min(o, c) for o, c in zip(opens, closes)]
    idx = pd.DatetimeIndex([start + dt.timedelta(minutes=k) for k in range(n)], tz=UTC)
    return pd.DataFrame({"open": opens, "high": highs, "low": lows, "close": closes, "volume": [volume] * n}, index=idx)
