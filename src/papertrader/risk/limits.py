"""Risk limits with hard bounds in code.

``HARD_BOUNDS`` is the outer envelope. A config file can make any limit
stricter, never looser: ``load_limits`` raises ``LimitConfigError`` (and the
system refuses to start) if a configured value is outside its bound. Changing a
bound requires a code change through git review; no runtime command, API call or
AI-generated instruction can change it.

All percentages are fractions of current account equity (0.01 == 1 %).
"""

from __future__ import annotations

import datetime as dt
import tomllib
from dataclasses import dataclass, fields, replace
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping


class LimitConfigError(ValueError):
    pass


@dataclass(frozen=True)
class RiskLimits:
    # Per trade and position
    risk_per_trade_pct: float = 0.005          # loss at the stop
    max_position_pct: float = 0.10             # notional of one position
    max_gross_exposure_pct: float = 0.50       # sum of all position notionals
    max_positions: int = 5
    # Activity
    max_entries_per_strategy_per_day: int = 3
    max_orders_per_day: int = 20
    # Loss limits
    daily_loss_halt_pct: float = 0.02          # stop new entries
    daily_loss_flatten_pct: float = 0.03       # close everything
    max_drawdown_pct: float = 0.10             # suspend until a human resets
    # Instruments
    min_price: float = 5.0
    min_avg_dollar_volume: float = 20_000_000.0
    # Session timing, minutes relative to the regular session
    entries_start_after_open_min: int = 15     # 09:45 on a normal day
    entries_stop_before_close_min: int = 30    # 15:30 on a normal day, 12:30 on a 13:00 close
    flat_before_close_min: int = 5             # 15:55 on a normal day
    # Market data health
    max_bar_age_s: int = 120
    max_missing_bars_30m: int = 3
    max_cross_source_deviation_pct: float = 0.01
    data_recovery_min: int = 10
    # Broker health
    max_consecutive_broker_failures: int = 3


# kind "max": configured value must be in (0, bound]. kind "min": value must be >= bound.
HARD_BOUNDS: Mapping[str, tuple[str, float]] = MappingProxyType({
    "risk_per_trade_pct": ("max", 0.01),
    "max_position_pct": ("max", 0.20),
    "max_gross_exposure_pct": ("max", 1.00),   # no margin, ever
    "max_positions": ("max", 10),
    "max_entries_per_strategy_per_day": ("max", 10),
    "max_orders_per_day": ("max", 50),
    "daily_loss_halt_pct": ("max", 0.03),
    "daily_loss_flatten_pct": ("max", 0.03),
    "max_drawdown_pct": ("max", 0.15),
    "min_price": ("min", 5.0),
    "min_avg_dollar_volume": ("min", 20_000_000.0),
    "entries_start_after_open_min": ("min", 5),
    "entries_stop_before_close_min": ("min", 15),
    "flat_before_close_min": ("min", 5),
    "max_bar_age_s": ("max", 300),
    "max_missing_bars_30m": ("max", 5),
    "max_cross_source_deviation_pct": ("max", 0.02),
    "data_recovery_min": ("min", 5),
    "max_consecutive_broker_failures": ("max", 5),
})

# Rules that are not configurable at all in phase 1.
LONG_ONLY = True
ALLOW_OPTIONS = False
ALLOW_MARGIN = False
ALLOW_CRYPTO = False
REQUIRE_STOP = True


def validate(limits: RiskLimits) -> RiskLimits:
    errors = []
    for f in fields(RiskLimits):
        value = getattr(limits, f.name)
        kind, bound = HARD_BOUNDS[f.name]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            errors.append(f"{f.name}: must be a number")
            continue
        if kind == "max" and not (0 < value <= bound):
            errors.append(f"{f.name}={value} is outside (0, {bound}]")
        if kind == "min" and value < bound:
            errors.append(f"{f.name}={value} is below the hard floor {bound}")
    if limits.daily_loss_halt_pct > limits.daily_loss_flatten_pct:
        errors.append("daily_loss_halt_pct must not exceed daily_loss_flatten_pct")
    if limits.entries_stop_before_close_min <= limits.flat_before_close_min:
        errors.append("entries must stop before the flat-by time")
    if errors:
        raise LimitConfigError("Invalid risk limits:\n  " + "\n  ".join(errors))
    return limits


def limits_from_mapping(values: Mapping[str, Any]) -> RiskLimits:
    known = {f.name: f.type for f in fields(RiskLimits)}
    unknown = sorted(set(values) - set(known))
    if unknown:
        raise LimitConfigError(f"Unknown risk settings: {', '.join(unknown)}")
    defaults = RiskLimits()
    coerced = {}
    for name, value in values.items():
        default = getattr(defaults, name)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise LimitConfigError(f"{name}: must be a number")
        if isinstance(default, int):
            if not float(value).is_integer():
                raise LimitConfigError(f"{name}: must be a whole number")
            value = int(value)
        coerced[name] = value
    return validate(replace(defaults, **coerced))


def load_limits(path: str | Path | None) -> RiskLimits:
    """Load ``[risk]`` from a TOML file. A missing path means defaults."""
    if path is None:
        return validate(RiskLimits())
    with open(path, "rb") as fh:
        data = tomllib.load(fh)
    return limits_from_mapping(data.get("risk", {}))


def session_times(limits: RiskLimits, open_: dt.datetime, close: dt.datetime) -> tuple[dt.datetime, dt.datetime, dt.datetime]:
    """(entries_start, entries_end, flat_by) for one regular session, early closes included."""
    entries_start = open_ + dt.timedelta(minutes=limits.entries_start_after_open_min)
    entries_end = close - dt.timedelta(minutes=limits.entries_stop_before_close_min)
    flat_by = close - dt.timedelta(minutes=limits.flat_before_close_min)
    return entries_start, entries_end, flat_by
