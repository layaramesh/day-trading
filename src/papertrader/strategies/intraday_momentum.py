"""Intraday momentum (Gao, Han, Li and Zhou, 2018, "Market intraday momentum").

The return from the previous close to the end of the first half hour predicts
the last half hour's return. Long-only adaptation: if that return exceeds
``threshold``, buy near the end of the day and let the flat-by rule close it.
The paper enters at 15:30; our entry window closes at 15:30, so the default
signal bar closes at 15:25 (``entry_minute`` 354). This deviation is tested,
not assumed harmless.
"""

from __future__ import annotations

import numpy as np

from .base import Signal, Strategy, StrategyContext


class IntradayMomentum(Strategy):
    id = "intraday_momentum"
    version = "1"

    @classmethod
    def default_params(cls):
        return {"first_min": 30, "entry_minute": 354, "threshold": 0.0, "stop_pct": 0.005}

    @classmethod
    def param_bounds(cls):
        return {"first_min": (5, 120), "entry_minute": (14, 358), "stop_pct": (0.001, 0.05)}

    def on_bar(self, ctx: StrategyContext) -> list[Signal]:
        p = self.params
        if ctx.minute != p["entry_minute"]:
            return []
        out = []
        for sym in self.symbols:
            d, h = ctx.day(sym), ctx.daily(sym)
            if d is None or h is None or len(h.close) == 0 or len(d) <= p["first_min"]:
                continue
            first = d.close[: p["first_min"]]
            first = first[~np.isnan(first)]
            close = d.close[-1]
            if len(first) == 0 or np.isnan(close):
                continue
            r1 = first[-1] / h.close[-1] - 1
            if r1 > p["threshold"]:
                out.append(Signal(sym, stop=float(close * (1 - p["stop_pct"])), tag=f"r1={r1:.4f}"))
        return out
