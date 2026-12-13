"""Random-entry baseline.

Keeps everything about a strategy's trades except the entry timing: same
number of trades, symbols, stop distances, targets (in R) and time stops, but
entries at random minutes of random sessions inside the entry window. If the
strategy cannot beat this, its entry rule adds nothing.
"""

from __future__ import annotations

import random
from collections import defaultdict

from ..strategies.base import Signal, Strategy, StrategyContext


class RandomEntry(Strategy):
    id = "random_entry"
    version = "1"

    def __init__(self, symbols, schedule: dict):
        super().__init__(symbols)
        self.schedule = schedule  # (date, minute) -> list of (symbol, stop_pct, target_r)

    def on_bar(self, ctx: StrategyContext) -> list[Signal]:
        out = []
        for sym, stop_pct, target_r in self.schedule.get((ctx.session.date, ctx.minute), ()):
            d = ctx.day(sym)
            if d is None:
                continue
            close = d.close[-1]
            if close != close:  # NaN
                continue
            stop = close * (1 - stop_pct)
            target = close + target_r * (close - stop) if target_r else None
            out.append(Signal(sym, stop=stop, target=target, tag="random"))
        return out


def make_schedule(trades, sessions, entry_minutes: tuple[int, int], seed: int) -> dict:
    rng = random.Random(seed)
    schedule: dict = defaultdict(list)
    for t in trades:
        stop_pct = (t.entry_price - t.stop) / t.entry_price
        target_r = (t.target - t.entry_price) / (t.entry_price - t.stop) if t.target else 0.0
        s = rng.choice(sessions)
        m = rng.randrange(*entry_minutes)
        schedule[(s.date, m)].append((t.symbol, stop_pct, target_r))
    return dict(schedule)
