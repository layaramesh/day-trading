"""Strategy interface.

A strategy turns closed bars into signals. It never sizes, places, or
risk-checks orders: the engine and the shared ``RiskEngine`` do that, the same
way in backtests and live paper trading.

Look-ahead protection: ``StrategyContext`` only exposes bars that have closed
by ``ctx.now``. Arrays are read-only views, so a strategy cannot modify data.
"""

from __future__ import annotations

import datetime as dt
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Mapping

import numpy as np

from ..data.calendar import Session

OPENING_MINUTES = 30


def opening_cumvol(volume: np.ndarray) -> np.ndarray:
    """Cumulative volume of the first OPENING_MINUTES minutes (missing bars count as 0)."""
    v = np.zeros(OPENING_MINUTES)
    head = np.nan_to_num(np.asarray(volume[:OPENING_MINUTES], dtype=float))
    v[: len(head)] = head
    return np.cumsum(v)


@dataclass(frozen=True)
class Signal:
    symbol: str
    stop: float                      # absolute stop price (required)
    target: float | None = None      # absolute take-profit price
    exit_after_min: int | None = None  # optional time stop, minutes after entry
    tag: str = ""


@dataclass(frozen=True)
class DayBars:
    """Today's regular-session bars for one symbol, closed bars only. NaN = no bar that minute."""
    minutes: np.ndarray   # minute offsets from the open, int
    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    volume: np.ndarray

    def __len__(self) -> int:
        return len(self.close)

    def last_close(self) -> float:
        valid = self.close[~np.isnan(self.close)]
        return float(valid[-1]) if len(valid) else float("nan")


@dataclass(frozen=True)
class DailyHistory:
    """Prior sessions only (never today), oldest first."""
    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    volume: np.ndarray
    dollar_volume: np.ndarray
    # cumulative volume over the first OPENING_MINUTES bars of each prior day, shape (days, OPENING_MINUTES)
    opening_volume: np.ndarray = field(default_factory=lambda: np.zeros((0, OPENING_MINUTES)))


@dataclass
class StrategyContext:
    session: Session
    now: dt.datetime                  # close time of the latest bar the strategy may see
    minute: int                       # index of that bar from the open (0 = first bar)
    _day: Mapping[str, DayBars]
    _daily: Mapping[str, DailyHistory]
    positions: Mapping[str, int] = field(default_factory=dict)

    def day(self, symbol: str) -> DayBars | None:
        return self._day.get(symbol)

    def daily(self, symbol: str) -> DailyHistory | None:
        return self._daily.get(symbol)


class Strategy(ABC):
    id: str = "base"
    version: str = "0"

    def __init__(self, symbols: list[str], **params: Any):
        self.symbols = list(symbols)
        defaults = self.default_params()
        unknown = set(params) - set(defaults)
        if unknown:
            raise ValueError(f"{self.id}: unknown parameters {sorted(unknown)}")
        self.params = {**defaults, **params}

    @classmethod
    def default_params(cls) -> dict[str, Any]:
        return {}

    @classmethod
    def param_bounds(cls) -> dict[str, tuple[float, float]]:
        """Allowed range per parameter. Robustness shifts are clipped to it."""
        return {}

    def on_session_start(self, session: Session) -> None:
        """Reset any per-day state."""

    @abstractmethod
    def on_bar(self, ctx: StrategyContext) -> list[Signal]:
        ...

    def describe(self) -> dict[str, Any]:
        return {"id": self.id, "version": self.version, "params": dict(self.params), "symbols": self.symbols}
