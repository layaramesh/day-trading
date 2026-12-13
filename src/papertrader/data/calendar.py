"""Market sessions. Sourced from Alpaca's calendar endpoint and cached as JSON."""

from __future__ import annotations

import datetime as dt
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable
from zoneinfo import ZoneInfo

NY = ZoneInfo("America/New_York")


@dataclass(frozen=True, order=True)
class Session:
    date: dt.date
    open: dt.datetime     # tz-aware, America/New_York
    close: dt.datetime

    @property
    def early_close(self) -> bool:
        return self.close.timetz().replace(tzinfo=None) < dt.time(16, 0)


def make_session(day: dt.date, open_: dt.time = dt.time(9, 30), close: dt.time = dt.time(16, 0)) -> Session:
    return Session(day, dt.datetime.combine(day, open_, tzinfo=NY), dt.datetime.combine(day, close, tzinfo=NY))


class MarketCalendar:
    def __init__(self, sessions: Iterable[Session]):
        self._by_date = {s.date: s for s in sessions}
        self.sessions = sorted(self._by_date.values())

    def session(self, day: dt.date) -> Session | None:
        return self._by_date.get(day)

    def between(self, start: dt.date, end: dt.date) -> list[Session]:
        return [s for s in self.sessions if start <= s.date <= end]

    # ------------------------------------------------------------ persistence
    def save(self, path: str | Path) -> None:
        rows = [{"date": s.date.isoformat(), "open": s.open.strftime("%H:%M"), "close": s.close.strftime("%H:%M")}
                for s in self.sessions]
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(rows, indent=0))

    @classmethod
    def load(cls, path: str | Path) -> "MarketCalendar":
        rows = json.loads(Path(path).read_text())
        return cls(make_session(dt.date.fromisoformat(r["date"]), dt.time.fromisoformat(r["open"]),
                                dt.time.fromisoformat(r["close"])) for r in rows)

    @classmethod
    def weekdays(cls, start: dt.date, end: dt.date, holidays: Iterable[dt.date] = ()) -> "MarketCalendar":
        """Plain weekday calendar for tests and synthetic data only."""
        hol = set(holidays)
        days = (start + dt.timedelta(n) for n in range((end - start).days + 1))
        return cls(make_session(d) for d in days if d.weekday() < 5 and d not in hol)
