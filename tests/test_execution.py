import datetime as dt
import json

import pandas as pd
import pytest

import synth
from conftest import make_intent, ny
from papertrader.execution.alpaca_broker import AlpacaPaperBroker
from papertrader.execution.broker import BrokerError
from papertrader.execution.order_manager import OrderManager
from papertrader.execution.reconcile import reconcile
from papertrader.execution.sim_broker import SimBroker
from papertrader.journal.db import Journal
from papertrader.risk.control import Controls
from papertrader.risk.engine import Decision
from papertrader.runner.bars import ReplayBars
from papertrader.runner.engine import Runner
from papertrader.safety.paper_guard import PaperCredentials, PaperOnlyViolation
from papertrader.strategies.base import Signal, Strategy

DAY = dt.date(2026, 12, 14)
OK = Decision(True, 10, ("entry allowed",))


@pytest.fixture
def setup(tmp_path):
    j = Journal(tmp_path / "j.sqlite3")
    b = SimBroker(prices={"SPY": 500.0})
    return j, b, OrderManager(b, j)


# ---------------------------------------------------------------- order manager
def test_entry_is_journaled_then_sent(setup):
    j, b, om = setup
    r = om.place_entry(make_intent(cid="pt-x"), OK, DAY)
    assert r.ok and j.order("pt-x")["status"] == "filled" and j.order("pt-x")["broker_order_id"]
    assert b.positions()["SPY"].qty == 10


def test_same_signal_never_sent_twice(setup):
    j, b, om = setup
    om.place_entry(make_intent(cid="pt-x"), OK, DAY)
    n = b.calls.count("submit_entry")
    r = om.place_entry(make_intent(cid="pt-x"), OK, DAY)
    assert not r.ok and "duplicate" in r.message and b.calls.count("submit_entry") == n


def test_lost_response_is_recovered_not_resent(setup):
    j, b, om = setup
    b.lose_response_next = 1
    r = om.place_entry(make_intent(cid="pt-x"), OK, DAY)
    assert r.ok and "recovered" in r.message
    assert b.positions()["SPY"].qty == 10 and b.calls.count("submit_entry") == 1


def test_broker_failure_is_recorded_and_counted(setup):
    j, b, om = setup
    b.fail_next = 2  # submit fails, and the follow-up lookup fails too
    r = om.place_entry(make_intent(cid="pt-x"), OK, DAY)
    assert not r.ok and om.consecutive_failures == 1 and j.order("pt-x")["status"] == "rejected"
    assert "SPY" not in b.positions()


def test_exit_cancels_protective_legs_first(setup):
    j, b, om = setup
    om.place_entry(make_intent(cid="pt-x", stop=495.0), OK, DAY)
    r = om.exit_position("SPY", 10, "flat", dt.datetime(2026, 12, 14, 20, 55, tzinfo=dt.timezone.utc))
    assert r.ok and "SPY" not in b.positions()
    assert b.calls.index("cancel_orders_for") < b.calls.index("submit_exit")
    assert b.tick({"SPY": 400.0}) == []  # no orphan stop left to fire


def test_stop_leg_fires_at_broker(setup):
    j, b, om = setup
    om.place_entry(make_intent(cid="pt-x", stop=495.0), OK, DAY)
    assert b.tick({"SPY": 494.0}) == ["pt-x"] and "SPY" not in b.positions()


# ---------------------------------------------------------------- reconcile
def test_reconcile_cancels_unsent_intents_and_flags_foreign_orders(setup):
    j, b, om = setup
    j.insert_order(client_order_id="pt-crash", strategy_id="orb", strategy_version="1", symbol="SPY", side="buy",
                   qty=1, order_type="market", trading_day=DAY)
    om.place_entry(make_intent(cid="pt-x"), OK, DAY)
    rep = reconcile(b, j)
    assert rep.clean and j.order("pt-crash")["status"] == "canceled"
    b.add_foreign_order("someone-else", "TSLA", 5)
    rep = reconcile(b, j)
    assert not rep.clean and rep.unknown_orders


# ---------------------------------------------------------------- alpaca adapter guard
def test_alpaca_adapter_is_built_on_the_paper_endpoint():
    broker = AlpacaPaperBroker(PaperCredentials("PKTEST", "secret"))
    assert "paper-api.alpaca.markets" in str(getattr(broker._c._base_url, "value", broker._c._base_url))


def test_alpaca_adapter_refuses_other_endpoints():
    class Fake:
        _base_url = "https://" + "api." + "alpaca.markets"
    with pytest.raises(PaperOnlyViolation):
        AlpacaPaperBroker(PaperCredentials("k", "s"), client=Fake())


# ---------------------------------------------------------------- runner, replaying a scripted day
class BuyAt(Strategy):
    id = "buy_at"
    version = "1"

    def __init__(self, minute, symbols=("AAA",), exit_after_min=None):
        super().__init__(list(symbols))
        self.minute = minute
        self.exit_after_min = exit_after_min

    def on_bar(self, ctx):
        if ctx.minute == self.minute:
            c = ctx.day("AAA").last_close()
            return [Signal("AAA", stop=c * 0.95, exit_after_min=self.exit_after_min)]
        return []


def _replay(tmp_path, *, shadow=False, minutes=390, strategy=None, broker=None, journal=None, kill_at=None, stop_feed_at=None):
    cal = synth.calendar(dt.date(2025, 1, 6), dt.date(2025, 3, 31))
    frames = synth.random_walk(cal, seed=8, vol=0.0005)
    day = cal.sessions[30]
    broker = broker or SimBroker(now=day.open)
    journal = journal or Journal(tmp_path / "j.sqlite3")
    controls = Controls(journal, tmp_path / "state")
    feed_frames = frames if stop_feed_at is None else {
        "AAA": frames["AAA"][frames["AAA"].index < day.open + dt.timedelta(minutes=stop_feed_at)]}
    runner = Runner([strategy or BuyAt(40)], broker, journal, controls, cal, ReplayBars(feed_frames, cal), shadow=shadow,
                    asset_classes={"AAA": "etf"})
    runner.startup(day.open)
    reports = []
    for k in range(1, minutes + 1):
        now = day.open + dt.timedelta(minutes=k)
        bar = frames["AAA"].loc[frames["AAA"].index == now - dt.timedelta(minutes=1)]
        broker.tick({"AAA": float(bar["close"].iloc[0])}, now)
        if kill_at == k:
            controls.engage_kill("test", "herc")
        reports.append(runner.tick(now))
    return runner, broker, journal, reports, day


def test_runner_trades_then_is_flat_by_close(tmp_path):
    runner, broker, journal, reports, day = _replay(tmp_path)
    buys = [r for r in journal.conn.execute("SELECT * FROM orders WHERE side='buy'")]
    assert len(buys) == 1
    assert broker.positions() == {}  # closed by the stop leg or the 15:55 flatten
    assert any(r.action == "flatten_all" for r in reports) or broker.calls.count("submit_entry") == 1


def test_shadow_mode_sends_nothing_but_logs_decisions(tmp_path):
    runner, broker, journal, reports, day = _replay(tmp_path, shadow=True)
    assert "submit_entry" not in broker.calls
    rows = journal.conn.execute("SELECT * FROM decisions WHERE kind='risk'").fetchall()
    assert len(rows) == 1 and rows[0]["approved"] == 1 and json.loads(rows[0]["payload"])["shadow"] is True


def test_restart_mid_day_does_not_duplicate(tmp_path):
    runner, broker, journal, _, day = _replay(tmp_path, minutes=60)
    assert broker.calls.count("submit_entry") == 1
    # a new runner process with the same journal and broker replays the same minutes
    runner2, broker2, journal2, _, _ = _replay(tmp_path, minutes=60, broker=broker, journal=journal)
    assert broker.calls.count("submit_entry") == 1


def test_kill_switch_flattens_and_blocks(tmp_path):
    runner, broker, journal, reports, day = _replay(tmp_path, strategy=BuyAt(40), kill_at=50, minutes=120)
    assert broker.positions() == {}
    assert any(r.action == "flatten_all" for r in reports[49:])


def test_stale_data_blocks_entries(tmp_path):
    runner, broker, journal, reports, day = _replay(tmp_path, strategy=BuyAt(40), stop_feed_at=30, minutes=60)
    assert "submit_entry" not in broker.calls
    assert not reports[-1].data_healthy


def test_broker_outage_blocks_entries(tmp_path):
    b = SimBroker()
    cal = synth.calendar(dt.date(2025, 1, 6), dt.date(2025, 3, 31))
    b.now = cal.sessions[30].open
    runner, broker, journal, reports, day = _replay(tmp_path, broker=b, minutes=30)
    b.fail_next = 3
    before = b.calls.count("submit_entry")
    reports = [runner.tick(day.open + dt.timedelta(minutes=k)) for k in range(31, 34)]
    assert runner.om.consecutive_failures == 3
    assert all(not r.broker_healthy for r in reports)
    assert b.calls.count("submit_entry") == before
    assert journal.conn.execute("SELECT COUNT(*) FROM events WHERE code='broker_error'").fetchone()[0] >= 3
    runner.tick(day.open + dt.timedelta(minutes=34))  # broker back: counter resets
    assert runner.om.consecutive_failures == 0


# ---------------------------------------------------------------- tradectl
def test_tradectl_round_trip(tmp_path, capsys):
    from papertrader.cli.tradectl import main
    sd = str(tmp_path / "state")

    def run(*args):
        code = main(["--state-dir", sd, *args])
        return code, json.loads(capsys.readouterr().out)

    assert run("status")[1]["state"] == "running"
    assert run("pause", "--reason", "lunch")[1]["state"] == "paused"
    assert run("resume")[1]["state"] == "running"
    assert run("kill", "--reason", "test")[1]["state"] == "killed"
    code, out = run("resume")
    assert code == 2 and not out["ok"]
    code, out = run("release", "--operator", "herc")  # not a terminal: refused
    assert code == 2 and "interactive" in out["error"]
    alerts = run("alerts")[1]["alerts"]
    assert [a["code"] for a in alerts][:2] == ["paused", "resumed"]
    rep = run("report", "daily")[1]
    assert "State now: killed" in rep["markdown"]


def test_runner_time_stop_exits_once(tmp_path):
    runner, broker, journal, reports, day = _replay(tmp_path, strategy=BuyAt(40, exit_after_min=30), minutes=120)
    sells = journal.conn.execute("SELECT * FROM orders WHERE side='sell'").fetchall()
    assert len(sells) == 1
    assert broker.positions() == {}
    d = journal.conn.execute("SELECT ts FROM decisions WHERE kind='time_stop'").fetchall()
    assert len(d) == 1
    assert dt.datetime.fromisoformat(d[0]["ts"]) == day.open + dt.timedelta(minutes=41 + 31)


def test_journal_migrates_old_orders_table(tmp_path):
    import sqlite3
    path = tmp_path / "old.sqlite3"
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE orders (client_order_id TEXT PRIMARY KEY, broker_order_id TEXT UNIQUE, strategy_id TEXT NOT NULL,"
                " strategy_version TEXT NOT NULL, symbol TEXT NOT NULL, side TEXT NOT NULL, qty INTEGER NOT NULL,"
                " order_type TEXT NOT NULL, limit_price REAL, stop_price REAL, take_profit REAL, status TEXT NOT NULL,"
                " created_at TEXT NOT NULL, updated_at TEXT NOT NULL, trading_day TEXT NOT NULL)")
    con.commit(); con.close()
    j = Journal(path)
    assert "exit_by" in {r[1] for r in j.conn.execute("PRAGMA table_info(orders)")}
