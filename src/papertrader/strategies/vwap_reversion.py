"""VWAP reversion on liquid names.

After the first ``warmup_min`` minutes, buy when price closes ``dev_pct`` or
more below the session VWAP. Target is the VWAP at signal time; stop is the
same distance below the entry (1R); time stop after ``max_hold_min``.
One entry per symbol per day.
"""

from __future__ import annotations

import numpy as np

from .base import Signal, Strategy, StrategyContext


class VwapReversion(Strategy):
    id = "vwap_reversion"
    version = "1"

    @classmethod
    def default_params(cls):
        return {"warmup_min": 30, "dev_pct": 0.008, "stop_mult": 1.0, "max_hold_min": 60}

    @classmethod
    def param_bounds(cls):
        return {"warmup_min": (5, 240), "dev_pct": (0.001, 0.05), "stop_mult": (0.25, 5.0), "max_hold_min": (5, 300)}

    def on_session_start(self, session):
        self._done: set[str] = set()

    def on_bar(self, ctx: StrategyContext) -> list[Signal]:
        p = self.params
        if ctx.minute < p["warmup_min"]:
            return []
        out = []
        for sym in self.symbols:
            if sym in self._done:
                continue
            d = ctx.day(sym)
            if d is None:
                continue
            ok = ~np.isnan(d.close) & ~np.isnan(d.volume)
            vol = d.volume[ok]
            if vol.sum() <= 0:
                continue
            typical = (d.high[ok] + d.low[ok] + d.close[ok]) / 3
            vwap = float((typical * vol).sum() / vol.sum())
            close = d.close[-1]
            if np.isnan(close) or close >= vwap * (1 - p["dev_pct"]):
                continue
            dist = vwap - close
            out.append(Signal(sym, stop=float(close - p["stop_mult"] * dist), target=vwap,
                              exit_after_min=p["max_hold_min"], tag=f"dev={(close / vwap - 1):.4f}"))
            self._done.add(sym)
        return out
