import datetime as dt
from zoneinfo import ZoneInfo

import pytest

from papertrader.risk.engine import (AccountState, ControlState, Instrument, OrderIntent, Position,
                                     SessionTimes, Side)
from papertrader.risk.limits import RiskLimits

NY = ZoneInfo("America/New_York")


def ny(h, m, day=dt.date(2026, 12, 14)):
    return dt.datetime.combine(day, dt.time(h, m), tzinfo=NY)


@pytest.fixture
def session():
    return SessionTimes(open=ny(9, 30), close=ny(16, 0))


@pytest.fixture
def limits():
    return RiskLimits()


def make_account(**kw):
    base = dict(equity=100_000.0, cash=100_000.0, start_of_day_equity=100_000.0, peak_equity=100_000.0)
    base.update(kw)
    return AccountState(**base)


def make_instrument(symbol="SPY", price=500.0, at=None, **kw):
    base = dict(symbol=symbol, asset_class="etf", last_price=price, last_price_time=at or ny(10, 0),
                avg_dollar_volume_20d=5e9)
    base.update(kw)
    return Instrument(**base)


def make_intent(symbol="SPY", entry=500.0, stop=495.0, qty=1000, cid="pt-1", strategy="orb", **kw):
    base = dict(strategy_id=strategy, strategy_version="1", symbol=symbol, side=Side.BUY, qty=qty,
                entry_price=entry, stop_price=stop, client_order_id=cid, signal_time=ny(10, 0))
    base.update(kw)
    return OrderIntent(**base)


__all__ = ["ny", "make_account", "make_instrument", "make_intent", "Position", "ControlState", "NY"]
