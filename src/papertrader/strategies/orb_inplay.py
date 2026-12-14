"""Opening-range breakout, only on symbols that are "in play" today.

Hypothesis from Zarattini, Barbon & Aziz (2024), "A Profitable Day Trading
Strategy for the U.S. Equity Market": opening-range breakouts work on stocks
with unusually high opening volume and fail on the rest. Our plain ORB (v1)
lost money on every symbol, so this tests whether a relative-volume filter
is the missing piece.

Rules (long only, at most one entry per symbol per day):
- Opening range = the first ``range_min`` bars. It must be bullish
  (last close above the first open) when ``require_up_range``.
- Relative volume = volume of those bars / the average volume of the same
  bars over the prior ``rvol_days`` sessions. Require ``rvol >= rvol_min``.
- From ``signal_from`` (bars from the open; the risk engine blocks entries in
  the first 15 minutes anyway) until ``signal_until``, buy on the first bar
  that closes above the range high.
- Stop: ``stop_atr`` x the 14-day ATR below the signal bar's close.
  No target: the position is held until the stop or the flat-by time.

Needs ``DailyHistory.opening_volume`` (first 30 minutes, cumulative).
"""

from __future__ import annotations

import numpy as np

from .base import OPENING_MINUTES, Signal, Strategy, StrategyContext


def atr(high: np.ndarray, low: np.ndarray, close: np.ndarray, n: int) -> float:
    if len(close) < n + 1:
        return float("nan")
    h, l, pc = high[-n:], low[-n:], close[-n - 1:-1]
    tr = np.maximum(h - l, np.maximum(np.abs(h - pc), np.abs(l - pc)))
    return float(np.mean(tr))


class OrbInPlay(Strategy):
    id = "orb_inplay"
    version = "1"

    @classmethod
    def default_params(cls):
        return {"range_min": 5, "rvol_min": 1.5, "rvol_days": 14, "atr_days": 14, "stop_atr": 0.10,
                "require_up_range": True, "signal_from": 14, "signal_until": 120}

    @classmethod
    def param_bounds(cls):
        return {"range_min": (1, OPENING_MINUTES), "rvol_min": (1.0, 10.0), "rvol_days": (5, 25), "atr_days": (5, 24),
                "stop_atr": (0.02, 1.0), "signal_from": (14, 358), "signal_until": (15, 358)}

    def on_session_start(self, session):
        self._done: set[str] = set()
        self._in_play: dict[str, tuple[float, float] | None] = {}

    def _qualify(self, ctx: StrategyContext, sym: str) -> tuple[float, float] | None:
        """Return (range_high, atr) if the symbol is in play today, else None. Decided once per day."""
        p = self.params
        d, h = ctx.day(sym), ctx.daily(sym)
        n = int(p["range_min"])
        if d is None or h is None or len(h.opening_volume) < p["rvol_days"]:
            return None
        rng_open, rng_close = d.open[:n], d.close[:n]
        if np.all(np.isnan(rng_close)):
            return None
        first_open = rng_open[~np.isnan(rng_open)][0]
        last_close = rng_close[~np.isnan(rng_close)][-1]
        if p["require_up_range"] and not last_close > first_open:
            return None
        today_vol = float(np.nansum(d.volume[:n]))
        typical = float(np.mean(h.opening_volume[-int(p["rvol_days"]):, n - 1]))
        if typical <= 0 or today_vol / typical < p["rvol_min"]:
            return None
        a = atr(h.high, h.low, h.close, int(p["atr_days"]))
        if not np.isfinite(a) or a <= 0:
            return None
        return float(np.nanmax(d.high[:n])), a

    def on_bar(self, ctx: StrategyContext) -> list[Signal]:
        p = self.params
        if ctx.minute < max(p["signal_from"], p["range_min"]) or ctx.minute > p["signal_until"]:
            return []
        out = []
        for sym in self.symbols:
            if sym in self._done:
                continue
            if sym not in self._in_play:
                self._in_play[sym] = self._qualify(ctx, sym)
            q = self._in_play[sym]
            if q is None:
                continue
            hi, a = q
            close = ctx.day(sym).close[-1]
            if np.isnan(close) or close <= hi:
                continue
            stop = close - p["stop_atr"] * a
            if stop <= 0:
                continue
            out.append(Signal(sym, stop=float(stop), tag="orb-inplay"))
            self._done.add(sym)
        return out
