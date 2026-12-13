import datetime as dt

from conftest import ny
from papertrader.data.health import DataHealthMonitor
from papertrader.risk.limits import RiskLimits

OPEN = ny(9, 30)


def feed(mon, sym, start, end, skip=()):
    t = start
    while t < end:
        if t not in skip:
            mon.observe_bar(sym, t, open_=100, high=101, low=99, close=100.5, volume=1000)
        t += dt.timedelta(minutes=1)


def test_starts_unhealthy_and_recovers_after_clean_period():
    mon = DataHealthMonitor(RiskLimits())
    feed(mon, "SPY", OPEN, ny(9, 41))
    r = mon.evaluate(ny(9, 41, ) + dt.timedelta(seconds=5), session_open=OPEN, symbols=["SPY"])
    assert not r.healthy and r.problems == ()
    feed(mon, "SPY", ny(9, 41), ny(9, 51))
    r = mon.evaluate(ny(9, 51, ) + dt.timedelta(seconds=5), session_open=OPEN, symbols=["SPY"])
    assert r.healthy


def test_stale_feed_suspends_then_needs_full_recovery():
    mon = DataHealthMonitor(RiskLimits())
    feed(mon, "SPY", OPEN, ny(10, 0))
    assert mon.evaluate(ny(9, 45), session_open=OPEN, symbols=["SPY"]).problems == ()
    assert mon.evaluate(ny(10, 0), session_open=OPEN, symbols=["SPY"]).healthy
    stale = mon.evaluate(ny(10, 3), session_open=OPEN, symbols=["SPY"])
    assert not stale.healthy and any("old" in p for p in stale.problems)
    feed(mon, "SPY", ny(10, 0), ny(10, 5))
    assert not mon.evaluate(ny(10, 5), session_open=OPEN, symbols=["SPY"]).healthy  # clean, but not long enough
    feed(mon, "SPY", ny(10, 5), ny(10, 15))
    assert mon.evaluate(ny(10, 15), session_open=OPEN, symbols=["SPY"]).healthy


def test_missing_bars_detected():
    mon = DataHealthMonitor(RiskLimits())
    gaps = {ny(10, m) for m in (2, 4, 6, 8)}
    feed(mon, "SPY", OPEN, ny(10, 20), skip=gaps)
    r = mon.evaluate(ny(10, 20), session_open=OPEN, symbols=["SPY"])
    assert any("missing" in p for p in r.problems)


def test_no_bars_since_open():
    mon = DataHealthMonitor(RiskLimits())
    r = mon.evaluate(ny(9, 40), session_open=OPEN, symbols=["SPY"])
    assert any("no bars" in p for p in r.problems)


def test_cross_source_deviation():
    mon = DataHealthMonitor(RiskLimits())
    feed(mon, "SPY", OPEN, ny(10, 0))
    mon.observe_cross_check("SPY", ny(9, 59), primary=101.5, secondary=100.0)
    r = mon.evaluate(ny(10, 0), session_open=OPEN, symbols=["SPY"])
    assert any("cross-check" in p for p in r.problems)


def test_bad_bars_rejected():
    mon = DataHealthMonitor(RiskLimits())
    assert mon.observe_bar("SPY", OPEN, open_=100, high=99, low=98, close=100, volume=1)
    assert mon.observe_bar("SPY", OPEN, open_=-1, high=1, low=-1, close=1, volume=1)
    assert mon.observe_bar("SPY", OPEN.replace(tzinfo=None), open_=100, high=101, low=99, close=100, volume=1)


def test_closed_market_not_evaluated():
    mon = DataHealthMonitor(RiskLimits())
    r = mon.evaluate(ny(8, 0), session_open=OPEN, symbols=["SPY"])
    assert r.problems == ()
