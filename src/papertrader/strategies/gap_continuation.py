"""Gap continuation.

If a stock opens at least ``gap_min`` above the prior close, still trades
above the open at the first allowed entry time, and the first minutes traded
on heavy relative volume, buy. Stop at the low of the day so far; target
``target_r`` times the risk. News conditioning is added once the news feed
is wired in; until then this tests the price-and-volume part only.
"""

from __future__ import annotations

import numpy as np

from .base import Signal, Strategy, StrategyContext


class GapContinuation(Strategy):
    id = "gap_continuation"
    version = "1"

    @classmethod
    def default_params(cls):
        return {"gap_min": 0.01, "signal_minute": 15, "rel_volume_min": 2.0, "target_r": 2.0}

    @classmethod
    def param_bounds(cls):
        return {"gap_min": (0.0, 0.2), "signal_minute": (14, 358), "rel_volume_min": (0.5, 20.0), "target_r": (0.25, 10.0)}

    def on_bar(self, ctx: StrategyContext) -> list[Signal]:
        p = self.params
        if ctx.minute != p["signal_minute"]:
            return []
        out = []
        for sym in self.symbols:
            d, h = ctx.day(sym), ctx.daily(sym)
            if d is None or h is None or len(h.close) < 20:
                continue
            opens = d.open[~np.isnan(d.open)]
            close = d.close[-1]
            if len(opens) == 0 or np.isnan(close):
                continue
            day_open = opens[0]
            gap = day_open / h.close[-1] - 1
            minutes = ctx.minute + 1
            expected = np.mean(h.volume[-20:]) * minutes / 390
            rel_vol = np.nansum(d.volume) / expected if expected > 0 else 0
            if gap >= p["gap_min"] and close > day_open and rel_vol >= p["rel_volume_min"]:
                stop = float(np.nanmin(d.low))
                if stop < close:
                    out.append(Signal(sym, stop=stop, target=close + p["target_r"] * (close - stop),
                                      tag=f"gap={gap:.3f} rv={rel_vol:.1f}"))
        return out
