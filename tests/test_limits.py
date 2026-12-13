import dataclasses

import pytest
from hypothesis import given, strategies as st

from papertrader.risk.limits import HARD_BOUNDS, LimitConfigError, RiskLimits, limits_from_mapping, load_limits, validate


def test_defaults_are_valid():
    validate(RiskLimits())
    assert load_limits(None) == RiskLimits()


def test_every_field_has_a_hard_bound():
    assert {f.name for f in dataclasses.fields(RiskLimits)} == set(HARD_BOUNDS)


@pytest.mark.parametrize("name", [n for n, (k, _) in HARD_BOUNDS.items() if k == "max"])
def test_config_cannot_loosen_a_maximum(name):
    bound = HARD_BOUNDS[name][1]
    looser = bound * 2 if isinstance(getattr(RiskLimits(), name), float) else int(bound) + 1
    with pytest.raises(LimitConfigError):
        limits_from_mapping({name: looser})


@pytest.mark.parametrize("name", [n for n, (k, _) in HARD_BOUNDS.items() if k == "min"])
def test_config_cannot_loosen_a_minimum(name):
    bound = HARD_BOUNDS[name][1]
    looser = bound / 2 if isinstance(getattr(RiskLimits(), name), float) else int(bound) - 1
    with pytest.raises(LimitConfigError):
        limits_from_mapping({name: looser})


def test_config_can_tighten():
    lim = limits_from_mapping({"risk_per_trade_pct": 0.0025, "max_positions": 3, "min_price": 10})
    assert lim.risk_per_trade_pct == 0.0025 and lim.max_positions == 3 and lim.min_price == 10


@pytest.mark.parametrize("bad", [{"unknown_limit": 1}, {"max_positions": 2.5}, {"max_positions": True},
                                 {"risk_per_trade_pct": "0.01"}, {"risk_per_trade_pct": 0},
                                 {"risk_per_trade_pct": -0.01}, {"daily_loss_halt_pct": 0.03, "daily_loss_flatten_pct": 0.02}])
def test_bad_config_refused(bad):
    with pytest.raises(LimitConfigError):
        limits_from_mapping(bad)


def test_load_from_toml(tmp_path):
    p = tmp_path / "risk.toml"
    p.write_text("[risk]\nmax_positions = 4\nrisk_per_trade_pct = 0.004\n")
    lim = load_limits(p)
    assert lim.max_positions == 4 and lim.risk_per_trade_pct == 0.004


def test_limits_are_immutable():
    lim = RiskLimits()
    with pytest.raises(dataclasses.FrozenInstanceError):
        lim.max_positions = 100  # type: ignore[misc]


@given(st.floats(min_value=1e-6, max_value=1.0, allow_nan=False))
def test_any_value_above_ceiling_is_refused(scale):
    bound = HARD_BOUNDS["risk_per_trade_pct"][1]
    value = bound * (1 + scale)
    with pytest.raises(LimitConfigError):
        limits_from_mapping({"risk_per_trade_pct": value})
