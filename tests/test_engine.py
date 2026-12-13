import datetime as dt

import pytest
from hypothesis import assume, given, settings, strategies as st

from conftest import ControlState, Position, make_account, make_instrument, make_intent, ny
from papertrader.risk.engine import Action, RiskEngine, SessionTimes, Side
from papertrader.risk.limits import RiskLimits

ENGINE = RiskEngine(RiskLimits())
OK = ControlState()
SESSION = SessionTimes(open=ny(9, 30), close=ny(16, 0))
NOW = ny(10, 0)


def check(intent=None, account=None, instrument=None, control=OK, now=NOW, session=SESSION):
    return ENGINE.check(intent or make_intent(), account or make_account(),
                        instrument if instrument is not None else make_instrument(), control, now, session)


def test_clean_entry_is_sized_by_risk_per_trade():
    d = check(make_intent(entry=500, stop=495, qty=1000))
    # 0.5% of 100k = 500 risk / 5 per share = 100 shares; position cap 10% = 20 shares binds first
    assert d.approved and d.qty == 20
    assert any("position size" in r for r in d.reasons)


def test_risk_per_trade_binds_with_wide_stop():
    d = check(make_intent(entry=500, stop=400, qty=1000))
    assert d.approved and d.qty == 5  # 500 / 100


def test_requested_qty_is_never_increased():
    d = check(make_intent(qty=3))
    assert d.approved and d.qty == 3


@pytest.mark.parametrize("control,msg", [
    (ControlState(kill_switch=True), "kill switch"),
    (ControlState(suspended=True), "suspended"),
    (ControlState(paused=True), "paused"),
    (ControlState(data_healthy=False), "market data"),
    (ControlState(broker_healthy=False), "broker"),
])
def test_control_state_blocks_entries(control, msg):
    d = check(control=control)
    assert not d.approved and msg in d.reasons[0]


def test_exits_always_allowed_even_with_kill_switch():
    account = make_account(positions={"SPY": Position("SPY", 10, 5000.0)}, cash=95_000)
    exit_ = make_intent(side=Side.SELL, qty=10, stop=None, cid="pt-exit")
    d = ENGINE.check(exit_, account, None, ControlState(kill_switch=True, data_healthy=False), ny(15, 59), SESSION)
    assert d.approved and d.qty == 10


def test_exit_cannot_oversell():
    account = make_account(positions={"SPY": Position("SPY", 10, 5000.0)})
    d = check(make_intent(side=Side.SELL, qty=11), account=account)
    assert not d.approved and "short" in d.reasons[0]


def test_short_entry_refused():
    d = check(make_intent(side=Side.SELL, qty=5))
    assert not d.approved and "short" in d.reasons[0]


def test_stop_required_and_below_entry():
    assert "stop-loss is required" in " ".join(check(make_intent(stop=None)).reasons)
    assert "stop must be below" in " ".join(check(make_intent(stop=501)).reasons)


def test_stale_plan_uses_higher_latest_price_for_risk():
    # plan says 500, market is now 520: risk per share is 25, not 5
    d = check(make_intent(entry=500, stop=495), instrument=make_instrument(price=520))
    assert d.approved and d.qty == 19  # position cap 10000/520 = 19; risk cap 500/25 = 20


@pytest.mark.parametrize("now,ok", [(ny(9, 44), False), (ny(9, 45), True), (ny(15, 29), True), (ny(15, 30), False)])
def test_entry_window(now, ok):
    d = check(now=now, instrument=make_instrument(at=now))
    assert d.approved is ok


def test_early_close_window():
    session = SessionTimes(open=ny(9, 30), close=ny(13, 0))
    assert not check(now=ny(12, 31), instrument=make_instrument(at=ny(12, 31)), session=session).approved
    assert check(now=ny(12, 29), instrument=make_instrument(at=ny(12, 29)), session=session).approved


def test_market_closed():
    assert not check(session=None).approved


def test_stale_latest_price_refused():
    assert not check(instrument=make_instrument(at=ny(9, 50))).approved


@pytest.mark.parametrize("kw", [dict(price=4.0), dict(avg_dollar_volume_20d=1e6), dict(asset_class="crypto"),
                                dict(asset_class="option"), dict(tradable=False)])
def test_instrument_filters(kw):
    price = kw.get("price", 500.0)
    d = check(make_intent(entry=price, stop=price * 0.99), instrument=make_instrument(**kw))
    assert not d.approved


def test_option_symbol_refused():
    assert not check(make_intent(symbol="SPY261218C00500000")).approved


def test_duplicate_client_id_refused():
    d = check(account=make_account(submitted_client_ids=frozenset({"pt-1"})))
    assert not d.approved and "duplicate" in " ".join(d.reasons)


def test_no_pyramiding_or_double_entry():
    held = make_account(positions={"SPY": Position("SPY", 5, 2500.0)})
    # a buy on a held symbol is an entry and is refused
    assert not check(account=held).approved
    working = make_account(open_entry_symbols=frozenset({"SPY"}))
    assert not check(account=working).approved


def test_max_positions():
    positions = {s: Position(s, 1, 100.0) for s in ["A", "B", "C", "D", "E"]}
    d = check(account=make_account(positions=positions))
    assert not d.approved and "simultaneous" in " ".join(d.reasons)


def test_order_and_strategy_counts():
    assert not check(account=make_account(orders_today=20)).approved
    assert not check(account=make_account(entries_today_by_strategy={"orb": 3})).approved
    assert check(account=make_account(entries_today_by_strategy={"other": 3})).approved


def test_gross_exposure_and_cash_caps():
    positions = {s: Position(s, 1, 12_000.0) for s in ["A", "B", "C", "D"]}  # 48k of 50k
    d = check(account=make_account(positions=positions, cash=52_000))
    assert d.approved and d.qty == 4  # (50k - 48k) / 500
    d = check(account=make_account(cash=1_000))
    assert d.approved and d.qty == 2


def test_daily_loss_halt_and_flatten():
    halt = check(account=make_account(equity=97_900, cash=97_900))
    assert not halt.approved and halt.action == Action.HALT_ENTRIES
    flat = check(account=make_account(equity=96_900, cash=96_900))
    assert not flat.approved and flat.action == Action.FLATTEN_ALL


def test_drawdown_suspends():
    d = check(account=make_account(equity=89_000, cash=89_000, start_of_day_equity=89_500, peak_equity=100_000))
    assert not d.approved and d.action == Action.SUSPEND


def test_account_action_flat_by_time():
    account = make_account(positions={"SPY": Position("SPY", 5, 2500.0)})
    assert ENGINE.account_action(account, OK, ny(15, 54), SESSION)[0] == Action.NONE
    assert ENGINE.account_action(account, OK, ny(15, 55), SESSION)[0] == Action.FLATTEN_ALL
    assert ENGINE.account_action(account, ControlState(kill_switch=True), ny(10, 0), SESSION)[0] == Action.FLATTEN_ALL


# ---------------------------------------------------------------- property: no approved entry breaks a cap
@settings(max_examples=400, deadline=None)
@given(
    equity=st.floats(1_000, 10_000_000),
    cash_frac=st.floats(0, 1),
    entry=st.floats(5, 2_000),
    stop_frac=st.floats(0.001, 0.5),
    latest_frac=st.floats(0.9, 1.1),
    qty=st.integers(1, 1_000_000),
    held=st.lists(st.floats(0, 30_000), max_size=4),
)
def test_no_approved_entry_breaches_a_limit(equity, cash_frac, entry, stop_frac, latest_frac, qty, held):
    lim = ENGINE.limits
    latest = entry * latest_frac
    assume(latest >= lim.min_price)
    positions = {f"H{i}": Position(f"H{i}", 1, v) for i, v in enumerate(held)}
    account = make_account(equity=equity, cash=equity * cash_frac, start_of_day_equity=equity, peak_equity=equity,
                           positions=positions)
    stop = entry * (1 - stop_frac)
    d = check(make_intent(entry=entry, stop=stop, qty=qty), account=account, instrument=make_instrument(price=latest))
    if not d.approved:
        assert d.qty == 0
        return
    worst_entry = max(entry, latest)
    eps = 1e-9 * equity
    assert 1 <= d.qty <= qty
    assert d.qty * (worst_entry - stop) <= equity * lim.risk_per_trade_pct + eps
    assert d.qty * worst_entry <= equity * lim.max_position_pct + eps
    assert account.gross_exposure + d.qty * worst_entry <= equity * lim.max_gross_exposure_pct + eps
    assert d.qty * worst_entry <= account.cash + eps
