"""Intraday momentum (Gao, Han, Li and Zhou, 2018, "Market intraday momentum").

The return from the previous close to the end of the first half hour (10:00)
predicts the last half hour's return; the paper finds the effect is stronger on
volatile days.

v1: signal at 15:25, no volatility filter.
v2: signal on the bar that closes at 15:29 (entry about 15:29, the latest our
    15:30 entry cut-off allows, one minute before the paper's 15:30), and an
    optional volatility filter: trade only when the first half hour's
    high-low range is at least ``min_vol_ratio`` times the average full-day
    range of the previous 20 sessions. Long-only, so only up-days trade.
    The stop is wide (default 1%) because the paper uses none; the flat-by
    rule closes the position at 15:55.
"""

from __future__ import annotations

import numpy as np

from .base import Signal, Strategy, StrategyContext


class IntradayMomentum(Strategy):
    id = "intraday_momentum"
    version = "2"

    @classmethod
    def default_params(cls):
        return {"first_min": 30, "entry_minute": 358, "threshold": 0.0, "stop_pct": 0.01, "min_vol_ratio": 0.0}

    @classmethod
    def param_bounds(cls):
        return {"first_min": (5, 120), "entry_minute": (14, 358), "stop_pct": (0.001, 0.05), "min_vol_ratio": (0.0, 3.0)}

    def on_bar(self, ctx: StrategyContext) -> list[Signal]:
        p = self.params
        if ctx.minute != p["entry_minute"]:
            return []
        out = []
        for sym in self.symbols:
            d, h = ctx.day(sym), ctx.daily(sym)
            if d is None or h is None or len(h.close) < 20 or len(d) <= p["first_min"]:
                continue
            first_close = d.close[: p["first_min"]]
            first_close = first_close[~np.isnan(first_close)]
            close = d.close[-1]
            if len(first_close) == 0 or np.isnan(close):
                continue
            r1 = first_close[-1] / h.close[-1] - 1
            if r1 <= p["threshold"]:
                continue
            if p["min_vol_ratio"] > 0:
                first_range = (np.nanmax(d.high[: p["first_min"]]) - np.nanmin(d.low[: p["first_min"]])) / h.close[-1]
                avg_range = float(np.mean((h.high[-20:] - h.low[-20:]) / h.close[-20:]))
                if avg_range <= 0 or first_range / avg_range < p["min_vol_ratio"]:
                    continue
            out.append(Signal(sym, stop=float(close * (1 - p["stop_pct"])), tag=f"r1={r1:.4f}"))
        return out
