"""Bar sources for the live runner.

``ReplayBars`` serves stored bars as if time were ``now`` (only bars closed by
then), for tests and shadow replays. ``AlpacaPollingBars`` polls Alpaca's REST
endpoint once per minute per symbol (10 symbols = 10 requests a minute, far
under the free plan's 200), which is simpler and more robust than a websocket
and recovers from disconnects by itself.
"""

from __future__ import annotations

import datetime as dt
from typing import Mapping, Protocol

import numpy as np
import pandas as pd

from ..data.calendar import MarketCalendar, Session
from ..strategies.base import OPENING_MINUTES, DailyHistory, opening_cumvol

MIN = dt.timedelta(minutes=1)


class BarSource(Protocol):
    def today(self, symbols: list[str], session: Session, now: dt.datetime) -> dict[str, pd.DataFrame]: ...
    def daily(self, symbols: list[str], before: dt.date, n: int = 60) -> dict[str, DailyHistory]: ...


def daily_from_minutes(df: pd.DataFrame, sessions: list[Session]) -> DailyHistory:
    rows, opening = [], []
    for s in sessions:
        day = df[(df.index >= s.open) & (df.index < s.close)]
        if len(day):
            rows.append((day["open"].iloc[0], day["high"].max(), day["low"].min(), day["close"].iloc[-1],
                         day["volume"].sum(), float((day["close"] * day["volume"]).sum())))
            grid = pd.date_range(s.open, periods=OPENING_MINUTES, freq="1min").tz_convert(df.index.tz)
            opening.append(opening_cumvol(day["volume"].reindex(grid).to_numpy(dtype=float)))
    a = np.array(rows, dtype=float).reshape(-1, 6)
    return DailyHistory(a[:, 0], a[:, 1], a[:, 2], a[:, 3], a[:, 4], a[:, 5],
                        opening_volume=np.array(opening, dtype=float).reshape(-1, OPENING_MINUTES))


class ReplayBars:
    def __init__(self, frames: Mapping[str, pd.DataFrame], calendar: MarketCalendar):
        self.frames, self.calendar = frames, calendar

    def today(self, symbols, session, now):
        out = {}
        for s in symbols:
            df = self.frames.get(s)
            if df is None:
                continue
            # a bar stamped t is complete at t + 1 minute
            out[s] = df[(df.index >= session.open) & (df.index + MIN <= now) & (df.index < session.close)]
        return out

    def daily(self, symbols, before, n=60):
        sessions = [s for s in self.calendar.sessions if s.date < before][-n:]
        return {s: daily_from_minutes(self.frames[s], sessions) for s in symbols if s in self.frames}


class AlpacaPollingBars:
    """Live bars from Alpaca's REST API (IEX feed on the free plan). Daily history from the local cache."""

    def __init__(self, historical, cache_frames_loader, calendar: MarketCalendar, feed: str = "iex"):
        self.hist = historical          # data.alpaca_source.AlpacaHistorical
        self.load_cache = cache_frames_loader
        self.calendar = calendar
        self.feed = feed
        self._daily: dict = {}

    def today(self, symbols, session, now):
        out = {}
        for s in symbols:
            df = self.hist.minute_bars(s, session.open.astimezone(dt.timezone.utc), now.astimezone(dt.timezone.utc))
            out[s] = df[(df.index + MIN <= now) & (df.index < session.close)]
        return out

    def daily(self, symbols, before, n=60):
        key = (tuple(symbols), before)
        if key not in self._daily:
            sessions = [s for s in self.calendar.sessions if s.date < before][-n:]
            frames = self.load_cache(symbols, sessions[0].open, sessions[-1].close)
            self._daily = {key: {s: daily_from_minutes(frames[s], sessions) for s in symbols if s in frames}}
        return self._daily[key]
