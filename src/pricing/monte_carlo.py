"""Monte Carlo prices of European options under Black-Scholes.

The terminal spot is sampled exactly, S_T = S exp((r - q - sigma^2/2) T + sigma sqrt(T) Z)
with Z standard normal, so an estimate carries statistical error only. The plain estimator
averages the discounted payoffs. The antithetic estimator pairs each Z with -Z. The
control-variate estimator subtracts the discounted terminal spot, whose mean S exp(-qT) is
known.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from pricing.black_scholes import SIGN, EuropeanOption, Market

ESTIMATORS = ('plain', 'antithetic', 'control variate')


@dataclass(frozen=True)
class Estimate:
    value: float
    standard_error: float


def price(option: EuropeanOption, market: Market, paths: int,
          seed: int | np.random.SeedSequence, estimator: str = 'plain') -> Estimate:
    """Mean discounted payoff over `paths` payoff evaluations and its standard error.

    Antithetic pairs use paths/2 normal draws, and each pair average counts as one sample.
    The control-variate coefficient is estimated from the same paths, which biases the
    estimate by a term of order 1/paths, far below the standard error.
    """
    if estimator not in ESTIMATORS:
        raise ValueError(f'Unknown estimator {estimator!r}')
    if not isinstance(paths, int) or paths < 2:
        raise ValueError('At least two integer paths are required to estimate a standard error')
    if estimator == 'antithetic' and (paths < 4 or paths % 2):
        raise ValueError('Antithetic sampling requires an even paths >= 4')
    omega = SIGN[option.kind]
    draws = paths//2 if estimator == 'antithetic' else paths
    normals = np.random.default_rng(seed).standard_normal(draws)
    log_drift = (market.rate - market.dividend_yield - market.volatility**2/2)*option.maturity
    total_volatility = market.volatility*np.sqrt(option.maturity)
    discount = np.exp(-market.rate*option.maturity)

    if total_volatility == 0:
        value = discount*max(omega*(market.spot*np.exp(log_drift) - option.strike), 0.)
        return Estimate(float(value), 0.)

    terminal = market.spot*np.exp(log_drift + total_volatility*normals)
    samples = discount*np.maximum(omega*(terminal - option.strike), 0)
    if estimator == 'antithetic':
        mirrored = market.spot*np.exp(log_drift - total_volatility*normals)
        samples = (samples + discount*np.maximum(omega*(mirrored - option.strike), 0))/2
    elif estimator == 'control variate':
        control = discount*terminal - market.spot*np.exp(-market.dividend_yield*option.maturity)
        samples = samples - np.cov(samples, control)[0, 1]/np.var(control, ddof=1)*control
    return Estimate(float(samples.mean()), float(samples.std(ddof=1)/np.sqrt(samples.size)))
