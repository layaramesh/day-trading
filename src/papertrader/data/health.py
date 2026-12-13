"""Market data health checks.

The runner feeds every received 1-minute bar and every cross-source price check
into ``DataHealthMonitor`` and calls ``evaluate`` on a timer. When any check
fails, entries are suspended; they resume only after the data has been clean for
``data_recovery_min`` minutes in a row. The monitor also starts unhealthy, so a
freshly started runner waits for a clean period before trading.

Note on Alpaca's free IEX feed: a minute with no IEX trades produces no bar.
That is why the watchlist is restricted to liquid names, and why a few missing
bars are tolerated before suspending.
"""

from __future__ import annotations

import datetime as dt
from collections import defaultdict, deque
from dataclasses import dataclass

from ..risk.limits import RiskLimits

BAR = dt.timedelta(minutes=1)
WINDOW = dt.timedelta(minutes=30)
CROSS_CHECK_MAX_AGE = dt.timedelta(minutes=5)


@dataclass(frozen=True)
class HealthReport:
    healthy: bool
    problems: tuple[str, ...]
    clean_since: dt.datetime | None


def _floor_minute(ts: dt.datetime) -> dt.datetime:
    return ts.replace(second=0, microsecond=0)


class DataHealthMonitor:
    def __init__(self, limits: RiskLimits):
        self.limits = limits
        self._bars: dict[str, deque[dt.datetime]] = defaultdict(lambda: deque(maxlen=600))
        self._cross: dict[str, tuple[dt.datetime, float, float]] = {}
        self._clean_since: dt.datetime | None = None
        self._healthy = False

    def observe_bar(self, symbol: str, bar_start: dt.datetime, *, open_: float, high: float, low: float,
                    close: float, volume: float) -> list[str]:
        """Record a bar; returns problems with the bar itself (it is still recorded only if valid)."""
        problems = []
        if bar_start.tzinfo is None:
            problems.append(f"{symbol}: bar timestamp has no timezone")
        if min(open_, high, low, close) <= 0 or volume < 0:
            problems.append(f"{symbol}: non-positive price or negative volume")
        if not (low <= min(open_, close) and high >= max(open_, close)):
            problems.append(f"{symbol}: OHLC values are inconsistent")
        if not problems:
            bars = self._bars[symbol]
            start = _floor_minute(bar_start)
            if not bars or start > bars[-1]:
                bars.append(start)
        return problems

    def observe_cross_check(self, symbol: str, ts: dt.datetime, primary: float, secondary: float) -> None:
        self._cross[symbol] = (ts, primary, secondary)

    def _problems(self, now: dt.datetime, session_open: dt.datetime, symbols: list[str]) -> list[str]:
        lim = self.limits
        problems = []
        max_age = dt.timedelta(seconds=lim.max_bar_age_s)
        for sym in symbols:
            bars = self._bars.get(sym)
            last_end = bars[-1] + BAR if bars else None
            if last_end is None:
                if now - session_open > max_age + BAR:
                    problems.append(f"{sym}: no bars received since the open")
            elif now - last_end > max_age:
                problems.append(f"{sym}: latest bar is {(now - last_end).total_seconds():.0f}s old")
            # missing bars over the last 30 minutes of the session
            window_start = max(_floor_minute(now - WINDOW), session_open)
            expected = int((_floor_minute(now) - window_start) / BAR)  # completed minutes only
            if expected > 0:
                received = sum(1 for b in (bars or ()) if window_start <= b < _floor_minute(now))
                missing = expected - received
                if missing > lim.max_missing_bars_30m:
                    problems.append(f"{sym}: {missing} of {expected} bars missing in the last 30 minutes")
            cross = self._cross.get(sym)
            if cross and now - cross[0] <= CROSS_CHECK_MAX_AGE and cross[2] > 0:
                dev = abs(cross[1] - cross[2]) / cross[2]
                if dev > lim.max_cross_source_deviation_pct:
                    problems.append(f"{sym}: price differs {dev:.2%} from the cross-check source")
        return problems

    def evaluate(self, now: dt.datetime, *, session_open: dt.datetime | None, symbols: list[str]) -> HealthReport:
        if session_open is None or now < session_open:
            # Market closed: nothing to check, and entries are refused by the session window anyway.
            return HealthReport(self._healthy, (), self._clean_since)
        problems = self._problems(now, session_open, symbols)
        if problems:
            self._clean_since = None
            self._healthy = False
        else:
            if self._clean_since is None:
                self._clean_since = now
            if now - self._clean_since >= dt.timedelta(minutes=self.limits.data_recovery_min):
                self._healthy = True
        return HealthReport(self._healthy, tuple(problems), self._clean_since)
