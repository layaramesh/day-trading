"""Gap-down reversal on index ETFs.

When a broad ETF opens at least ``gap_min`` below the prior close and is still
below the prior close at the first allowed entry time, buy and target a fill
of the gap (the prior close). Market filter: with ``require_uptrend`` the
prior close must be above its ``trend_days``-day average, so the strategy only
buys dips in an uptrend. Stop: ``stop_mult`` times the gap distance below the
entry. Everything is closed by the flat-by time.
"""

from __future__ import annotations

import numpy as np

from .base import Signal, Strategy, StrategyContext


class GapReversal(Strategy):
    id = "gap_reversal"
    version = "1"

    @classmethod
    def default_params(cls):
        return {"gap_min": 0.005, "gap_max": 0.03, "signal_minute": 14, "stop_mult": 1.0,
                "require_uptrend": True, "trend_days": 20}

    @classmethod
    def param_bounds(cls):
        return {"gap_min": (0.001, 0.05), "gap_max": (0.01, 0.10), "signal_minute": (14, 358),
                "stop_mult": (0.25, 5.0), "trend_days": (5, 200)}

    def on_bar(self, ctx: StrategyContext) -> list[Signal]:
        p = self.params
        if ctx.minute != p["signal_minute"]:
            return []
        out = []
        for sym in self.symbols:
            d, h = ctx.day(sym), ctx.daily(sym)
            if d is None or h is None or len(h.close) < max(p["trend_days"], 2):
                continue
            opens = d.open[~np.isnan(d.open)]
            close = d.close[-1]
            if len(opens) == 0 or np.isnan(close):
                continue
            prev_close = float(h.close[-1])
            gap = opens[0] / prev_close - 1
            if not (-p["gap_max"] <= gap <= -p["gap_min"]) or close >= prev_close:
                continue
            if p["require_uptrend"] and prev_close <= float(np.mean(h.close[-p["trend_days"]:])):
                continue
            stop = close - p["stop_mult"] * (prev_close - opens[0])
            if stop <= 0 or stop >= close:
                continue
            out.append(Signal(sym, stop=float(stop), target=prev_close, tag=f"gap={gap:.4f}"))
        return out
