import datetime as dt

import pytest

from papertrader.execution.ids import client_order_id
from papertrader.journal.db import DuplicateOrder, Journal
from papertrader.risk.control import RELEASE_PHRASE, ControlError, Controls

UTC = dt.timezone.utc
T = dt.datetime(2026, 12, 14, 15, 0, tzinfo=UTC)
DAY = dt.date(2026, 12, 14)


def order(j, cid="pt-a", **kw):
    base = dict(client_order_id=cid, strategy_id="orb", strategy_version="1", symbol="SPY", side="buy",
                qty=10, order_type="market", trading_day=DAY, stop_price=495.0)
    base.update(kw)
    j.insert_order(**base)


def test_duplicate_order_refused(tmp_path):
    j = Journal(tmp_path / "j.sqlite3")
    order(j)
    with pytest.raises(DuplicateOrder):
        order(j)


def test_journal_survives_restart(tmp_path):
    path = tmp_path / "j.sqlite3"
    j = Journal(path)
    order(j)
    j.update_order("pt-a", status="accepted", broker_order_id="b-1")
    j.record_decision("risk", ts=T, symbol="SPY", approved=True, reasons=["entry allowed"])
    j.snapshot_equity(T, 100_000, 95_000, 5_000)
    j.close()
    j2 = Journal(path)
    assert j2.order("pt-a")["status"] == "accepted"
    assert j2.client_ids() == frozenset({"pt-a"})
    assert [r["symbol"] for r in j2.open_orders()] == ["SPY"]
    assert j2.peak_equity() == 100_000
    with pytest.raises(DuplicateOrder):
        order(j2)


def test_fill_replay_is_idempotent(tmp_path):
    j = Journal(tmp_path / "j.sqlite3")
    order(j)
    kw = dict(client_order_id="pt-a", ts=T, symbol="SPY", side="buy", qty=10, price=500.0, broker_fill_id="f-1")
    assert j.add_fill(**kw) is True
    assert j.add_fill(**kw) is False


def test_naive_timestamps_rejected(tmp_path):
    j = Journal(tmp_path / "j.sqlite3")
    with pytest.raises(ValueError):
        j.record_decision("note", ts=dt.datetime(2026, 12, 14, 10, 0))


def test_event_outbox(tmp_path):
    j = Journal(tmp_path / "j.sqlite3")
    a = j.add_event("info", "x", "first")
    j.add_event("critical", "y", "second")
    assert [e["message"] for e in j.events_after(a)] == ["second"]


def test_client_order_id_is_deterministic():
    t = dt.datetime(2026, 12, 14, 10, 15, tzinfo=UTC)
    a = client_order_id("orb", "1", "spy", "BUY", t)
    assert a == client_order_id("orb", "1", "SPY", "buy", t)
    assert a != client_order_id("orb", "2", "SPY", "buy", t)
    assert a != client_order_id("orb", "1", "SPY", "buy", t + dt.timedelta(minutes=1))
    assert len(a) <= 48
    with pytest.raises(ValueError):
        client_order_id("orb", "1", "SPY", "buy", t.replace(tzinfo=None))


# ---------------------------------------------------------------- controls
@pytest.fixture
def controls(tmp_path):
    return Controls(Journal(tmp_path / "j.sqlite3"), tmp_path / "state")


def test_kill_switch_engages_and_blocks_resume(controls):
    controls.engage_kill("test", "herc")
    assert controls.kill_engaged()
    assert controls.snapshot(data_healthy=True, broker_healthy=True).kill_switch
    with pytest.raises(ControlError):
        controls.resume("herc")


def test_kill_file_alone_counts(controls):
    controls.kill_file.write_text("manual")
    assert controls.kill_engaged()


def test_release_needs_terminal_and_phrase(controls):
    controls.engage_kill("test", "runner")
    controls.suspend("drawdown", "runner")
    with pytest.raises(ControlError):
        controls.release(RELEASE_PHRASE, interactive=False, operator="laya")
    with pytest.raises(ControlError):
        controls.release("yes", interactive=True, operator="laya")
    assert controls.kill_engaged()
    controls.release(RELEASE_PHRASE, interactive=True, operator="laya")
    state = controls.snapshot(data_healthy=True, broker_healthy=True)
    assert not state.kill_switch and not state.suspended and not state.paused


def test_pause_and_resume(controls):
    controls.pause("lunch", "herc")
    assert controls.snapshot(data_healthy=True, broker_healthy=True).paused
    controls.resume("herc")
    assert not controls.snapshot(data_healthy=True, broker_healthy=True).paused


def test_suspension_survives_restart(tmp_path):
    c = Controls(Journal(tmp_path / "j.sqlite3"), tmp_path / "state")
    c.suspend("drawdown", "runner")
    c.journal.close()
    c2 = Controls(Journal(tmp_path / "j.sqlite3"), tmp_path / "state")
    assert c2.snapshot(data_healthy=True, broker_healthy=True).suspended
