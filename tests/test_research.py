import datetime as dt
import math

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

import synth
from papertrader.backtest.costs import CostModel
from papertrader.data.bars import BarDataError, ParquetBarCache, data_hash, validate_bars
from papertrader.data.calendar import MarketCalendar
from papertrader.research.registry import HoldoutAlreadyUsed, Registry
from papertrader.research.stats import (bootstrap_p_value, deflated_sharpe, expected_max_sharpe,
                                        probabilistic_sharpe)
from papertrader.research.validation import (ValidationConfig, Validator, render_markdown, split_holdout,
                                             walk_forward_windows)
from papertrader.strategies.registry import STRATEGIES


# ---------------------------------------------------------------- statistics
def test_psr_known_value():
    z = 0.1 * math.sqrt(252) / math.sqrt(1 + 0.5 * 0.01)
    assert probabilistic_sharpe(0.1, 0.0, 253, 0.0, 3.0) == pytest.approx(norm.cdf(z))


def test_dsr_equals_psr_for_one_trial_and_falls_with_more_trials():
    base = dict(sr=0.08, n_obs=500, skew=0.0, kurtosis=3.0, sr_variance=0.002)
    one = deflated_sharpe(n_trials=1, **base)
    assert one == pytest.approx(probabilistic_sharpe(0.08, 0.0, 500, 0.0, 3.0))
    assert deflated_sharpe(n_trials=10, **base) < one
    assert deflated_sharpe(n_trials=1000, **base) < deflated_sharpe(n_trials=10, **base)
    assert expected_max_sharpe(100, 0.002) > expected_max_sharpe(10, 0.002) > 0


def test_bootstrap_p_value():
    assert bootstrap_p_value(10, np.zeros(99)) == pytest.approx(0.01)
    assert bootstrap_p_value(-1, np.zeros(99)) == 1.0


# ---------------------------------------------------------------- splits
def test_walk_forward_windows_do_not_overlap_and_test_follows_train():
    cal = synth.calendar(dt.date(2025, 1, 6), dt.date(2025, 12, 31))
    wins = walk_forward_windows(cal.sessions, 60, 20)
    assert len(wins) >= 5
    tests = [d.date for _, test in wins for d in test]
    assert len(tests) == len(set(tests))
    for train, test in wins:
        assert train[-1].date < test[0].date and len(train) == 60 and len(test) == 20


def test_holdout_is_the_most_recent_period():
    cal = synth.calendar(dt.date(2024, 1, 1), dt.date(2025, 12, 31))
    dev, hold = split_holdout(cal.sessions, 12)
    assert dev[-1].date < hold[0].date and hold[-1].date == dt.date(2025, 12, 31)
    assert hold[0].date >= dt.date(2025, 1, 1)


# ---------------------------------------------------------------- registry
def test_holdout_opens_once_per_version(tmp_path):
    reg = Registry(tmp_path / "r.sqlite3")
    reg.open_holdout("orb", "1")
    with pytest.raises(HoldoutAlreadyUsed):
        reg.open_holdout("orb", "1")
    reg.open_holdout("orb", "2")


def test_trial_counts_accumulate(tmp_path):
    reg = Registry(tmp_path / "r.sqlite3")
    reg.add_trials("orb", 4)
    assert reg.add_trials("orb", 3) == 7


# ---------------------------------------------------------------- data
def test_validate_bars_rejects_bad_data():
    cal = synth.calendar(dt.date(2025, 1, 6), dt.date(2025, 1, 6))
    df = synth.scripted_day(cal.sessions[0], [100.0] * 5)
    validate_bars(df)
    bad = df.copy()
    bad.iloc[2, bad.columns.get_loc("high")] = 50
    with pytest.raises(BarDataError):
        validate_bars(bad)
    with pytest.raises(BarDataError):
        validate_bars(df.tz_localize(None))
    with pytest.raises(BarDataError):
        validate_bars(pd.concat([df, df.iloc[:1]]))


def test_parquet_cache_round_trip_and_hash(tmp_path):
    cal = synth.calendar(dt.date(2025, 1, 27), dt.date(2025, 2, 7))
    frames = synth.random_walk(cal, seed=5)
    cache = ParquetBarCache(tmp_path, "sip")
    cache.write("AAA", frames["AAA"])
    cache.write("AAA", frames["AAA"])  # idempotent
    back = cache.read("AAA", frames["AAA"].index[0], frames["AAA"].index[-1] + pd.Timedelta(minutes=1))
    pd.testing.assert_frame_equal(back, frames["AAA"], check_freq=False)
    assert cache.months_present("AAA") == {"2025-01", "2025-02"}
    assert data_hash({"AAA": back}) == data_hash(frames)


def test_calendar_round_trip(tmp_path):
    cal = MarketCalendar.weekdays(dt.date(2025, 11, 24), dt.date(2025, 11, 28), holidays=[dt.date(2025, 11, 27)])
    cal.save(tmp_path / "cal.json")
    assert [s.date for s in MarketCalendar.load(tmp_path / "cal.json").sessions] == [s.date for s in cal.sessions]


# ---------------------------------------------------------------- strategies
@pytest.mark.parametrize("sid", sorted(STRATEGIES))
def test_each_strategy_runs_and_is_deterministic(sid):
    cal = synth.calendar(dt.date(2025, 1, 6), dt.date(2025, 4, 30))
    frames = synth.random_walk(cal, symbols=("AAA", "BBB"), seed=11, vol=0.0012)
    from papertrader.backtest.engine import Backtester
    cls = STRATEGIES[sid]
    a = Backtester([cls(["AAA", "BBB"])], frames, cal).run(dt.date(2025, 2, 17), dt.date(2025, 4, 30))
    b = Backtester([cls(["AAA", "BBB"])], frames, cal).run(dt.date(2025, 2, 17), dt.date(2025, 4, 30))
    assert [(t.symbol, t.entry_time, round(t.pnl, 6)) for t in a.trades] == [(t.symbol, t.entry_time, round(t.pnl, 6)) for t in b.trades]
    for t in a.trades:
        assert t.stop < t.entry_price
        assert t.exit_time >= t.entry_time  # an entry fills at a bar open; that same bar can hit the stop


def test_unknown_strategy_parameter_refused():
    with pytest.raises(ValueError):
        STRATEGIES["orb"](["AAA"], not_a_param=1)


# ---------------------------------------------------------------- end to end: noise must not be promoted
def test_validator_rejects_a_strategy_on_pure_noise(tmp_path):
    cal = synth.calendar(dt.date(2024, 7, 1), dt.date(2025, 6, 30))
    frames = synth.random_walk(cal, symbols=("AAA",), seed=21, vol=0.0012)
    reg = Registry(tmp_path / "r.sqlite3")
    cfg = ValidationConfig(holdout_months=2, wf_train_sessions=40, wf_test_sessions=40, min_oos_trades=30,
                           random_samples=5)
    v = Validator(STRATEGIES["orb"], ["AAA"], frames, cal, registry=reg, data_hash=data_hash(frames),
                  param_grid={"target_r": [1.0, 2.0]}, config=cfg, asset_classes={"AAA": "etf"})
    report = v.run(cal.sessions[0].date, cal.sessions[-1].date)
    assert not report.passed
    assert len(report.windows) >= 3
    names = [g.name for g in report.gates]
    assert any("deflated" in n for n in names) and any("random entry" in n for n in names)
    md = render_markdown(report)
    assert "NOT PROMOTED" in md
    kinds = {r["kind"] for r in reg.experiments()}
    assert {"wf-train", "wf-test", "random-baseline", "cost-stress", "param-shift"} <= kinds
    assert reg.trials("orb") == 2


def test_cli_grid_parsing():
    from papertrader.research.cli import _parse_grid
    assert _parse_grid(["target_r=1,2.5", "stop=mid,low"]) == {"target_r": [1, 2.5], "stop": ["mid", "low"]}


# ---------------------------------------------------------------- harness fixes found on real data
def _validator(cls_id, tmp_path, **cfg):
    cal = synth.calendar(dt.date(2025, 1, 6), dt.date(2025, 2, 28))
    frames = synth.random_walk(cal, seed=2)
    return Validator(STRATEGIES[cls_id], ["AAA"], frames, cal, registry=Registry(tmp_path / "r.sqlite3"),
                     data_hash="x", config=ValidationConfig(**cfg))


def test_whole_number_from_cli_still_shifts_as_float(tmp_path):
    v = _validator("orb", tmp_path)
    assert v.shifted_values("target_r", 1) == [(0.8, pytest.approx(0.8)), (1.2, pytest.approx(1.2))]


def test_integer_params_move_at_least_one(tmp_path):
    v = _validator("orb", tmp_path)
    assert [x for _, x in v.shifted_values("range_min", 6)] == [5, 7]
    assert v.shifted_values("range_min", 5) == [(1.2, 6)]  # 4 is below the bound, so only the upward shift runs
    assert [x for _, x in v.shifted_values("range_min", 15)] == [12, 18]


def test_shifts_stay_inside_entry_window(tmp_path):
    v = _validator("intraday_momentum", tmp_path)
    assert v.shifted_values("entry_minute", 354) == [(0.8, 283), (1.2, 358)]
    g = _validator("gap_continuation", tmp_path)
    assert g.shifted_values("signal_minute", 15) == [(0.8, 14), (1.2, 18)]
    assert g.shifted_values("signal_minute", 14) == [(1.2, 17)]  # the clipped-back shift is skipped


def test_too_few_random_samples_cannot_pass(tmp_path):
    cal = synth.calendar(dt.date(2024, 7, 1), dt.date(2025, 6, 30))
    frames = synth.random_walk(cal, seed=21, vol=0.0012)
    cfg = ValidationConfig(holdout_months=2, wf_train_sessions=40, wf_test_sessions=40, min_oos_trades=30, random_samples=3)
    v = Validator(STRATEGIES["orb"], ["AAA"], frames, cal, registry=Registry(tmp_path / "r.sqlite3"), data_hash="x", config=cfg)
    report = v.run(cal.sessions[0].date, cal.sessions[-1].date)
    gate = next(g for g in report.gates if "random entry" in g.name)
    assert gate.passed is False and "only 3 samples" in str(gate.value)
    assert any("parameters moved" in n and "target_r" in n for n in report.notes)


# ---------------------------------------------------------------- ETF strategies and data checks
def _gap_setup(gap_open, day_closes, prev_trend_up=True):
    from test_backtest_engine import flat_history
    cal = synth.calendar(dt.date(2025, 1, 6), dt.date(2025, 3, 31))
    warm, test = cal.sessions[:25], cal.sessions[25]
    hist = []
    for k, s in enumerate(warm):
        px = 90 + k * 0.4 if prev_trend_up else 110 - k * 0.4
        hist.append(synth.scripted_day(s, [px] * 390))
    prev = 90 + 24 * 0.4 if prev_trend_up else 110 - 24 * 0.4
    opens = [prev * (1 + gap_open)] + list(day_closes[:-1])
    day = synth.scripted_day(test, day_closes, opens=opens)
    return cal, {"AAA": pd.concat(hist + [day])}, test, prev


def test_gap_reversal_targets_the_prior_close():
    from papertrader.backtest.engine import Backtester
    from papertrader.strategies.gap_reversal import GapReversal
    prev = 99.6
    closes = [prev * 0.99] * 60 + [prev * 1.001] * 330
    cal, frames, day, prev = _gap_setup(-0.01, closes)
    bt = Backtester([GapReversal(["AAA"])], frames, cal, asset_classes={"AAA": "etf"})
    res = bt.run(day.date, day.date)
    assert len(res.trades) == 1
    t = res.trades[0]
    assert t.exit_reason == "target" and t.exit_price == pytest.approx(prev)


def test_gap_reversal_respects_trend_filter():
    from papertrader.backtest.engine import Backtester
    from papertrader.strategies.gap_reversal import GapReversal
    prev = 110 - 24 * 0.4
    closes = [prev * 0.99] * 390
    cal, frames, day, _ = _gap_setup(-0.01, closes, prev_trend_up=False)
    res = Backtester([GapReversal(["AAA"])], frames, cal, asset_classes={"AAA": "etf"}).run(day.date, day.date)
    assert res.trades == []
    res = Backtester([GapReversal(["AAA"], require_uptrend=False)], frames, cal, asset_classes={"AAA": "etf"}).run(day.date, day.date)
    assert len(res.trades) == 1


def test_suspicious_moves_flags_unadjusted_split():
    from papertrader.data.bars import suspicious_moves
    cal = synth.calendar(dt.date(2025, 1, 6), dt.date(2025, 1, 10))
    days = [synth.scripted_day(s, [100.0 if k < 2 else 50.0] * 390) for k, s in enumerate(cal.sessions)]
    df = pd.concat(days)
    flags = suspicious_moves(df, cal.sessions)
    assert flags == [{"date": "2025-01-08", "kind": "overnight", "move": -0.5}]


def test_parallel_validation_matches_sequential(tmp_path):
    cal = synth.calendar(dt.date(2024, 7, 1), dt.date(2025, 6, 30))
    frames = synth.random_walk(cal, seed=21, vol=0.0012)
    out = []
    for workers in (1, 2):
        cfg = ValidationConfig(holdout_months=2, wf_train_sessions=40, wf_test_sessions=40, min_oos_trades=30,
                               random_samples=3, workers=workers)
        v = Validator(STRATEGIES["orb"], ["AAA"], frames, cal, registry=Registry(tmp_path / f"r{workers}.sqlite3"),
                      data_hash="x", param_grid={"target_r": [1.0, 2.0]}, config=cfg, asset_classes={"AAA": "etf"})
        r = v.run(cal.sessions[0].date, cal.sessions[-1].date)
        out.append(([(g.name, g.passed, str(g.value)) for g in r.gates], r.oos.as_dict(), [w.params for w in r.windows]))
    assert out[0] == out[1]


def _inplay_setup(open_volume_mult):
    cal = synth.calendar(dt.date(2025, 1, 6), dt.date(2025, 3, 31))
    warm, test = cal.sessions[:25], cal.sessions[25]
    hist = []
    for k, s in enumerate(warm):
        closes = [100.0 + (0.5 if m % 2 else -0.5) for m in range(390)]  # 1-point daily range
        hist.append(synth.scripted_day(s, closes))
    closes = [100.0 + 0.02 * m for m in range(5)] + [100.1] * 9 + [100.5] * 376
    day = synth.scripted_day(test, closes)
    day.iloc[:5, day.columns.get_loc("volume")] *= open_volume_mult
    return cal, {"AAA": pd.concat(hist + [day])}, test


@pytest.mark.parametrize("mult,expected", [(3.0, 1), (1.2, 0)])
def test_orb_inplay_needs_relative_volume(mult, expected):
    from papertrader.backtest.engine import Backtester
    from papertrader.strategies.orb_inplay import OrbInPlay
    cal, frames, day = _inplay_setup(mult)
    res = Backtester([OrbInPlay(["AAA"])], frames, cal, asset_classes={"AAA": "etf"}).run(day.date, day.date)
    assert len(res.trades) == expected
    if expected:
        t = res.trades[0]
        assert t.stop == pytest.approx(100.5 - 0.1 * 1.0, abs=0.01)  # 0.1 x ATR(14) of 1.0
        assert t.exit_reason == "flat"


def test_daily_history_opening_volume_matches_runner():
    from papertrader.runner.bars import daily_from_minutes
    cal, frames, day = _inplay_setup(3.0)
    h = daily_from_minutes(frames["AAA"], [day])
    assert h.opening_volume.shape == (1, 30)
    assert h.opening_volume[0, 4] == pytest.approx(5 * 300_000.0)
    assert h.opening_volume[0, 29] == pytest.approx(5 * 300_000.0 + 25 * 100_000.0)
