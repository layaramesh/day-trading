"""Opening-range breakout (hypothesis carried over from the reference repo).

Long when a bar closes above the high of the first ``range_min`` minutes.
Stop at the range midpoint (or low); target ``target_r`` times the risk, or
hold until the flat-by time when ``target_r`` is 0. One entry per symbol per day.
"""

from __future__ import annotations

import numpy as np

from .base import Signal, Strategy, StrategyContext


class OpeningRangeBreakout(Strategy):
    id = "orb"
    version = "1"

    @classmethod
    def default_params(cls):
        return {"range_min": 15, "stop": "mid", "target_r": 1.0, "min_range_pct": 0.002, "buffer_pct": 0.0}

    @classmethod
    def param_bounds(cls):
        return {"range_min": (5, 120), "target_r": (0.25, 10.0), "min_range_pct": (0.0, 0.05), "buffer_pct": (0.0, 0.02)}

    def on_session_start(self, session):
        self._done: set[str] = set()

    def on_bar(self, ctx: StrategyContext) -> list[Signal]:
        p = self.params
        if ctx.minute < p["range_min"]:
            return []
        out = []
        for sym in self.symbols:
            if sym in self._done:
                continue
            d = ctx.day(sym)
            if d is None:
                continue
            hi, lo = np.nanmax(d.high[: p["range_min"]]), np.nanmin(d.low[: p["range_min"]])
            close = d.close[-1]
            if np.isnan(hi) or np.isnan(lo) or np.isnan(close) or (hi - lo) / lo < p["min_range_pct"]:
                continue
            if close > hi * (1 + p["buffer_pct"]):
                stop = (hi + lo) / 2 if p["stop"] == "mid" else lo
                target = close + p["target_r"] * (close - stop) if p["target_r"] > 0 else None
                out.append(Signal(sym, stop=float(stop), target=target, tag="orb-breakout"))
                self._done.add(sym)
        return out
