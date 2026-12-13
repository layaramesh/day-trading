import datetime as dt

import numpy as np
import pandas as pd
import pytest

import synth
from papertrader.backtest.costs import CostModel
from papertrader.backtest.engine import Backtester
from papertrader.backtest.metrics import compute, max_drawdown
from papertrader.data.calendar import MarketCalendar
from papertrader.risk.limits import RiskLimits
from papertrader.strategies.base import Signal, Strategy

ZERO = CostModel(slippage_bps_etf=0, slippage_bps_stock=0, range_fraction=0, sec_fee_per_dollar_sold=0,
                 taf_per_share_sold=0, taf_max_per_trade=0)


class FireAt(Strategy):
    """Buys AAA once at a given minute with a stop/target given in absolute prices."""
    id = "fire"

    def __init__(self, minute, stop, target=None, exit_after=None, days=None):
        super().__init__(["AAA"])
        self.minute, self.stop, self.target, self.exit_after, self.days = minute, stop, target, exit_after, days

    def on_bar(self, ctx):
        if ctx.minute == self.minute and (self.days is None or ctx.session.date in self.days):
            return [Signal("AAA", stop=self.stop, target=self.target, exit_after_min=self.exit_after)]
        return []


def flat_history(cal, price=100.0):
    """Warm-up history at a flat price so the liquidity filter passes, then the test day appended by caller."""
    frames = []
    for s in cal.sessions:
        frames.append(synth.scripted_day(s, [price] * 390))
    return pd.concat(frames)


def setup(day_closes, *, highs=None, lows=None, opens=None, n_warm=25):
    cal = synth.calendar(dt.date(2025, 1, 6), dt.date(2025, 3, 31))
    warm_sessions, test = cal.sessions[:n_warm], cal.sessions[n_warm]
    df = pd.concat([flat_history(MarketCalendar(warm_sessions)),
                    synth.scripted_day(test, day_closes, highs=highs, lows=lows, opens=opens)])
    return cal, {"AAA": df}, test


def run(strategy, cal, frames, day, costs=ZERO, limits=None):
    bt = Backtester([strategy], frames, cal, costs=costs, limits=limits, asset_classes={"AAA": "etf"})
    return bt.run(day.date, day.date)


def test_strategy_sees_only_closed_bars_and_cannot_modify_them():
    seen = []

    class Spy(Strategy):
        id = "spy"

        def on_bar(self, ctx):
            d = ctx.day("AAA")
            seen.append((ctx.minute, len(d), d.close[-1]))
            with pytest.raises(ValueError):
                d.close[0] = 0.0
            return []

    closes = list(np.linspace(100, 101, 390))
    cal, frames, day = setup(closes)
    run(Spy(["AAA"]), cal, frames, day)
    assert all(n == m + 1 for m, n, _ in seen)
    assert all(abs(c - closes[m]) < 1e-12 for m, _, c in seen)


def test_entry_fills_at_next_bar_open_with_slippage():
    closes = [100.0] * 390
    opens = [100.0] * 390
    opens[21] = 100.5
    cal, frames, day = setup(closes, opens=opens, highs=[max(o, c) for o, c in zip(opens, closes)])
    costs = CostModel(slippage_bps_etf=10, range_fraction=0)
    res = run(FireAt(20, stop=99.0), cal, frames, day, costs=costs)
    t = res.trades[0]
    assert t.entry_time == day.open.astimezone(dt.timezone.utc) + dt.timedelta(minutes=21)
    assert t.entry_price == pytest.approx(100.5 * 1.001)


def test_stop_first_when_bar_hits_both():
    closes = [100.0] * 390
    highs, lows = [100.0] * 390, [100.0] * 390
    highs[30], lows[30] = 103.0, 98.0
    cal, frames, day = setup(closes, highs=highs, lows=lows)
    t = run(FireAt(20, stop=99.0, target=102.0), cal, frames, day).trades[0]
    assert t.exit_reason == "stop" and t.exit_price == 99.0


def test_gap_through_stop_fills_at_open():
    closes = [100.0] * 30 + [97.0] * 360
    opens = [100.0] * 30 + [97.0] * 360
    cal, frames, day = setup(closes, opens=opens)
    t = run(FireAt(20, stop=99.0), cal, frames, day).trades[0]
    assert t.exit_reason == "stop" and t.exit_price == 97.0


def test_target_fills_at_limit():
    closes = [100.0] * 50 + [103.0] * 340
    highs = [100.0] * 50 + [103.0] * 340
    cal, frames, day = setup(closes, highs=highs)
    t = run(FireAt(20, stop=99.0, target=102.0), cal, frames, day).trades[0]
    assert t.exit_reason == "target" and t.exit_price == 102.0


def test_time_stop():
    cal, frames, day = setup([100.0] * 390)
    t = run(FireAt(20, stop=99.0, exit_after=30), cal, frames, day).trades[0]
    assert t.exit_reason == "time"
    assert t.exit_time == day.open.astimezone(dt.timezone.utc) + dt.timedelta(minutes=51)


def test_flat_by_close_and_nothing_overnight():
    cal, frames, day = setup([100.0] * 390)
    res = run(FireAt(20, stop=99.0), cal, frames, day)
    t = res.trades[0]
    assert t.exit_reason == "flat"
    assert t.exit_time.astimezone(day.open.tzinfo).time() == dt.time(15, 55)


def test_entry_window_enforced_by_shared_risk_gate():
    cal, frames, day = setup([100.0] * 390)
    res = run(FireAt(5, stop=99.0), cal, frames, day)  # 09:36 close: before 09:45
    assert res.trades == [] and not res.decisions[0]["approved"]
    assert "outside entry window" in res.decisions[0]["reasons"][0]


def test_position_sized_by_risk_gate():
    cal, frames, day = setup([100.0] * 390)
    t = run(FireAt(20, stop=99.0), cal, frames, day).trades[0]
    assert t.qty == 100  # min(500 risk / 1 per share = 500, 10% of 100k / 100 = 100)


def test_costs_reduce_pnl():
    closes = [100.0] * 50 + [101.0] * 340
    cal, frames, day = setup(closes)
    free = run(FireAt(20, stop=99.0), cal, frames, day).trades[0]
    costly = run(FireAt(20, stop=99.0), cal, frames, day, costs=CostModel()).trades[0]
    assert costly.pnl < free.pnl
    assert costly.fees > 0


def test_daily_loss_halts_entries():
    # a 3% drop with a full 20% position costs well under the 2% halt, so force a big position via looser stop
    closes = [100.0] * 25 + [80.0] * 365
    opens = [100.0] * 25 + [80.0] * 365
    cal, frames, day = setup(closes, opens=opens)

    class Twice(Strategy):
        id = "twice"

        def on_bar(self, ctx):
            if ctx.minute in (20, 200):
                return [Signal("AAA", stop=ctx.day("AAA").close[-1] * 0.5)]
            return []
    res = run(Twice(["AAA"]), cal, frames, day)
    assert len(res.trades) == 1  # 10% position lost 20% = 2% of equity: halt, no second entry
    assert any("halt_entries" in e or "flatten" in e for e in res.events)


def test_deterministic():
    cal = synth.calendar(dt.date(2025, 1, 6), dt.date(2025, 3, 28))
    frames = synth.random_walk(cal, seed=3)
    from papertrader.strategies.orb import OpeningRangeBreakout
    a = Backtester([OpeningRangeBreakout(["AAA"])], frames, cal).run(dt.date(2025, 2, 17), dt.date(2025, 3, 28))
    b = Backtester([OpeningRangeBreakout(["AAA"])], frames, cal).run(dt.date(2025, 2, 17), dt.date(2025, 3, 28))
    assert [(t.entry_time, t.pnl) for t in a.trades] == [(t.entry_time, t.pnl) for t in b.trades]
    assert a.equity.equals(b.equity)
    assert len(a.trades) > 5


def test_metrics_by_hand():
    eq = pd.Series([101_000.0, 99_990.0, 102_000.0], index=pd.to_datetime(["2025-01-02", "2025-01-03", "2025-01-06"]))
    assert max_drawdown(eq, 100_000) == pytest.approx(1 - 99_990 / 101_000)

    class R:  # minimal result
        equity = eq
        trades = []
    m = compute(R, 100_000)
    rets = np.array([0.01, 99_990 / 101_000 - 1, 102_000 / 99_990 - 1])
    assert m.total_return == pytest.approx(0.02)
    assert m.sharpe == pytest.approx(rets.mean() / rets.std(ddof=1) * np.sqrt(252))
