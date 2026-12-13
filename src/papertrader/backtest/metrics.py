"""Performance metrics computed from a backtest result."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from scipy import stats

TRADING_DAYS = 252


@dataclass(frozen=True)
class Metrics:
    sessions: int
    trades: int
    total_return: float
    cagr: float
    sharpe: float              # annualised, daily returns, zero risk-free rate
    sortino: float
    max_drawdown: float        # positive fraction
    volatility: float          # annualised
    win_rate: float
    profit_factor: float
    expectancy_usd: float      # mean net P&L per trade
    avg_r: float               # mean R multiple per trade
    exposure: float            # share of sessions with at least one trade
    skew: float
    kurtosis: float            # non-excess (normal = 3)
    sharpe_per_period: float   # daily, not annualised (for the deflated Sharpe ratio)

    def as_dict(self) -> dict:
        return asdict(self)


def daily_returns(equity: pd.Series, starting_equity: float) -> pd.Series:
    prev = equity.shift(1)
    prev.iloc[0] = starting_equity if len(equity) else starting_equity
    return equity / prev - 1.0


def max_drawdown(equity: pd.Series, starting_equity: float) -> float:
    if equity.empty:
        return 0.0
    curve = pd.concat([pd.Series([starting_equity]), equity.reset_index(drop=True)])
    peak = curve.cummax()
    return float(((peak - curve) / peak).max())


def compute(result, starting_equity: float) -> Metrics:
    eq = result.equity
    n = len(eq)
    rets = daily_returns(eq, starting_equity) if n else pd.Series(dtype=float)
    final = float(eq.iloc[-1]) if n else starting_equity
    total = final / starting_equity - 1
    years = n / TRADING_DAYS
    cagr = (final / starting_equity) ** (1 / years) - 1 if years > 0 and final > 0 else 0.0
    sd = float(rets.std(ddof=1)) if n > 1 else 0.0
    mean = float(rets.mean()) if n else 0.0
    sr_p = mean / sd if sd > 0 else 0.0
    downside = rets[rets < 0]
    dd_sd = float(np.sqrt((downside ** 2).sum() / n)) if n and len(downside) else 0.0

    pnls = np.array([t.pnl for t in result.trades], dtype=float)
    rs = np.array([t.r_multiple for t in result.trades], dtype=float)
    wins, losses = pnls[pnls > 0], pnls[pnls < 0]
    trade_days = {t.entry_time.date() for t in result.trades}
    return Metrics(
        sessions=n,
        trades=len(pnls),
        total_return=total,
        cagr=cagr,
        sharpe=sr_p * math.sqrt(TRADING_DAYS),
        sortino=(mean / dd_sd * math.sqrt(TRADING_DAYS)) if dd_sd > 0 else 0.0,
        max_drawdown=max_drawdown(eq, starting_equity),
        volatility=sd * math.sqrt(TRADING_DAYS),
        win_rate=float(len(wins) / len(pnls)) if len(pnls) else 0.0,
        profit_factor=float(wins.sum() / -losses.sum()) if len(losses) and losses.sum() < 0 else (math.inf if len(wins) else 0.0),
        expectancy_usd=float(pnls.mean()) if len(pnls) else 0.0,
        avg_r=float(np.nanmean(rs)) if len(rs) else 0.0,
        exposure=len(trade_days) / n if n else 0.0,
        skew=float(stats.skew(rets, bias=False)) if n > 2 and sd > 0 else 0.0,
        kurtosis=float(stats.kurtosis(rets, fisher=False, bias=False)) if n > 3 and sd > 0 else 3.0,
        sharpe_per_period=sr_p,
    )


def buy_and_hold(frames_close_by_day: pd.Series, starting_equity: float) -> pd.Series:
    """Equity of holding a benchmark from the first session close to each later close."""
    px = frames_close_by_day.dropna()
    return starting_equity * px / px.iloc[0]
