"""Transport bounds on small problems with known answers, and the closed forms they use."""

import math

import numpy as np
import pytest
from scipy.special import ndtr, ndtri

from pricing import black_scholes, transport
from pricing.black_scholes import EuropeanOption, Market


def test_atoms_keep_the_mean_and_the_upper_integrals_of_the_quantile_function():
    # The top k of n atoms sum to n int_{1-k/n}^1 q(u) du = n F N(s - z_{n-k}), z_i = N^-1(i/n)
    count, mean, total_volatility = 8, 1.3, .4
    atoms = transport.lognormal_atoms(mean, total_volatility, count)
    assert np.all(np.diff(atoms) > 0)
    assert atoms.mean() == pytest.approx(mean, rel=1e-15)
    for k in range(1, count):
        top = atoms[-k:].sum()/count
        assert top == pytest.approx(mean*ndtr(total_volatility - ndtri(1 - k/count)), rel=1e-13)


def test_coupling_bounds_of_two_point_marginals():
    atoms = np.array([0., 1.])
    lower, upper = transport.coupling_bounds(np.abs(atoms[:, None] - atoms[None, :]))
    assert (lower, upper) == (pytest.approx(0., abs=1e-12), pytest.approx(1., abs=1e-12))


def test_unique_martingale_coupling_fixes_both_bounds_and_both_hedges():
    # x = 0.9 must go to 0.8 and 1.2 with weights 3/4 and 1/4, x = 1.1 with 1/4 and 3/4
    first_atoms, second_atoms = np.array([.9, 1.1]), np.array([.8, 1.2])
    cost = np.abs(second_atoms[None, :] - first_atoms[:, None])
    assert transport.martingale_bounds(first_atoms, second_atoms, cost) == (
        pytest.approx(.15, abs=1e-12), pytest.approx(.15, abs=1e-12))
    for bound in ('lower', 'upper'):
        hedge = transport.martingale_hedge(first_atoms, second_atoms, cost, bound)
        assert hedge.value == pytest.approx(.15, abs=1e-12)


def test_vanilla_portfolio_reproduces_the_payoff_on_the_atoms():
    atoms = np.array([.6, .8, .95, 1.05, 1.3, 1.7])
    payoff = np.array([2., -1., .5, .2, 3., -4.])
    cash, forward, quantities = transport.vanilla_portfolio(atoms, payoff)
    strikes = atoms[1:-1]
    options = np.where(strikes[None, :] < 1, np.maximum(strikes[None, :] - atoms[:, None], 0),
                       np.maximum(atoms[:, None] - strikes[None, :], 0))
    assert cash + forward*(atoms - 1) + options@quantities == pytest.approx(payoff, abs=1e-12)


def test_closed_forms_reduce_to_vanilla_options():
    # A riskless second asset turns the exchange option into a call struck at its forward
    first = Market(spot=100., rate=.05, dividend_yield=.02, volatility=.2)
    riskless = Market(spot=95., rate=.05, dividend_yield=.01, volatility=0.)
    call = EuropeanOption('call', 95*math.exp(.04), 1.)
    assert black_scholes.exchange_option(first, riskless, 1., .3) == pytest.approx(
        black_scholes.price(call, first), rel=1e-14)
    # A forward start at time 0 is an at-the-money straddle
    straddle = sum(black_scholes.price(EuropeanOption(kind, 100., 1.), first)
                   for kind in ('call', 'put'))
    assert black_scholes.forward_start_straddle(first, 0., 1.) == pytest.approx(straddle,
                                                                               rel=1e-14)


@pytest.mark.parametrize('volatility,maturity', [(.2, 1.), (0., 1.), (.2, 0.)])
def test_identical_exchange_marginals_and_zero_effective_volatility(volatility, maturity):
    market = Market(100., .05, .02, volatility)
    assert black_scholes.exchange_option(market, market, maturity, 1.) == 0
    lower, upper = transport.exchange_couplings(market, market, maturity)
    assert lower == 0
    assert upper == pytest.approx(
        black_scholes.exchange_option(market, market, maturity, -1.), abs=1e-11)


def test_primal_probabilities_and_interpolated_hedge_on_a_known_problem():
    x, y = np.array([.9, 1.1]), np.array([.8, 1.2])
    cost = np.abs(y[None, :] - x[:, None])
    result = transport.martingale_coupling(x, y, cost, 'upper')
    assert result.probabilities == pytest.approx(np.array([[.375, .125], [.125, .375]]))
    hedge = transport.martingale_hedge(x, y, cost, 'upper')
    actual = transport.interpolated_hedge(hedge, x, y, x[:, None], y[None, :])
    assert actual == pytest.approx(cost, abs=1e-12)


def test_static_extension_matches_its_vanilla_portfolio_between_atoms_and_in_tails():
    atoms = np.array([.6, .8, .95, 1.05, 1.3, 1.7])
    payoff = np.array([2., -1., .5, .2, 3., -4.])
    points = np.array([.2, .7, 1., 1.6, 2.5])
    cash, forward, quantities = transport.vanilla_portfolio(atoms, payoff)
    strikes = atoms[1:-1]
    options = np.maximum(np.where(strikes < 1, strikes - points[:, None],
                                   points[:, None] - strikes), 0)
    expected = cash + forward*(points - 1) + options@quantities
    hedge = transport.Hedge(0., payoff, np.zeros(len(atoms)), np.zeros(len(atoms)))
    actual = transport.interpolated_hedge(hedge, atoms, atoms, points, np.ones(len(points)))
    assert actual == pytest.approx(expected, abs=1e-12)
