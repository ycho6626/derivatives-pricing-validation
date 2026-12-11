"""Inputs and reproducibility of the Monte Carlo and Crank-Nicolson pricers."""

import numpy as np
import pytest

from pricing import finite_difference, monte_carlo
from pricing.black_scholes import EuropeanOption, Market

MARKET = Market(spot=100., rate=.05, dividend_yield=.02, volatility=.2)
CALL = EuropeanOption('call', 100., 1.)


def test_monte_carlo_is_reproducible_from_its_seed():
    for estimator in monte_carlo.ESTIMATORS:
        first = monte_carlo.price(CALL, MARKET, 2**10, 7, estimator)
        assert first == monte_carlo.price(CALL, MARKET, 2**10, 7, estimator)
        assert first != monte_carlo.price(CALL, MARKET, 2**10, 8, estimator)
    with pytest.raises(ValueError):
        monte_carlo.price(CALL, MARKET, 2**10, 7, 'stratified')


def test_antithetic_estimator_pairs_each_draw_with_its_negative():
    # Eight payoff evaluations from four draws, with
    # ln S_T = ln S + (r - q - sigma^2/2) T + sigma sqrt(T) Z
    normals = np.random.default_rng(3).standard_normal(4)
    terminal = 100*np.exp(.01 + .2*np.stack([normals, -normals]))
    payoffs = np.exp(-.05)*np.maximum(terminal - 100, 0)
    estimate = monte_carlo.price(CALL, MARKET, 8, 3, 'antithetic')
    assert estimate.value == pytest.approx(payoffs.mean(), rel=1e-14)
    assert estimate.standard_error == pytest.approx(payoffs.mean(axis=0).std(ddof=1)/2, rel=1e-14)


def test_grid_requires_the_spot_on_a_node_and_the_rannacher_start():
    with pytest.raises(ValueError):
        finite_difference.price(CALL, MARKET, 101, 100)
    with pytest.raises(ValueError):
        finite_difference.price(CALL, MARKET, 100, 1)
