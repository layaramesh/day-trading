"""Statistics for strategy validation.

Deflated Sharpe ratio: Bailey and Lopez de Prado (2014), "The Deflated Sharpe
Ratio: Correcting for Selection Bias, Backtest Overfitting and Non-Normality".
All Sharpe ratios here are per period (daily), not annualised.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.stats import norm

EULER_GAMMA = 0.5772156649015329


def probabilistic_sharpe(sr: float, sr_benchmark: float, n_obs: int, skew: float, kurtosis: float) -> float:
    """P(true SR > sr_benchmark) given the observed per-period SR. ``kurtosis`` is non-excess."""
    if n_obs < 2:
        return 0.0
    denom = 1 - skew * sr + (kurtosis - 1) / 4 * sr ** 2
    if denom <= 0:
        return 0.0
    return float(norm.cdf((sr - sr_benchmark) * math.sqrt(n_obs - 1) / math.sqrt(denom)))


def expected_max_sharpe(n_trials: int, sr_variance: float) -> float:
    """Expected maximum SR among ``n_trials`` unskilled trials (the DSR benchmark)."""
    if n_trials <= 1 or sr_variance <= 0:
        return 0.0
    sd = math.sqrt(sr_variance)
    return sd * ((1 - EULER_GAMMA) * norm.ppf(1 - 1 / n_trials) + EULER_GAMMA * norm.ppf(1 - 1 / (n_trials * math.e)))


def deflated_sharpe(sr: float, n_obs: int, skew: float, kurtosis: float, n_trials: int, sr_variance: float) -> float:
    return probabilistic_sharpe(sr, expected_max_sharpe(n_trials, sr_variance), n_obs, skew, kurtosis)


def bootstrap_p_value(observed: float, baseline_samples: np.ndarray) -> float:
    """Share of baseline samples at least as good as the observed value (with +1 smoothing)."""
    samples = np.asarray(baseline_samples, dtype=float)
    return float((1 + np.sum(samples >= observed)) / (1 + len(samples)))
