"""Regressions for truncation, cancellation, limiting contracts and instrument ordering."""

import math
from decimal import Decimal, localcontext

import numpy as np
import pytest

from pricing import black_scholes, curve, finite_difference, hull_white, monte_carlo, quadrature
from pricing.black_scholes import EuropeanOption, Market
from pricing.greeks import bump_and_revalue


@pytest.mark.parametrize('rate,volatility,maturity,forward_moneyness', [
    (.1, .01, 1., 1.), (-.1, .01, 1., 1.), (.05, .005, 1., 1.),
    (.05, .02, 5., 1.), (.05, .2, 1/365, 1.), (-.03, .4, 5., .8),
    (.05, .8, 2., 1.2), (.01, .05, .25, .8),
])
@pytest.mark.parametrize('kind', ['call', 'put'])
def test_pde_across_drift_volatility_maturity_and_moneyness(
        rate, volatility, maturity, forward_moneyness, kind):
    market = Market(100., rate, 0., volatility)
    option = EuropeanOption(kind, 100*math.exp(rate*maturity)*forward_moneyness, maturity)
    expected = black_scholes.price(option, market)
    actual = finite_difference.price(option, market, 1600, 1600)
    assert actual == pytest.approx(expected, rel=2e-4, abs=1e-4)


def variance_reference(a, sigma, tau):
    """Evaluate the original exponential identity in 80-digit decimal arithmetic."""
    with localcontext() as context:
        context.prec = 80
        a, sigma, tau = (Decimal(str(value)) for value in (a, sigma, tau))
        if a == 0:
            return float(sigma**2*tau**3/3)
        return float((sigma/a)**2*(tau + 2/a*(-a*tau).exp()
                                   - (-2*a*tau).exp()/(2*a) - 3/(2*a)))


def flat_curve():
    return curve.ZeroCurve(np.array([0., 30.]), np.array([0., -.9]))


@pytest.mark.parametrize('a', [0., 1e-8, 1e-5, .001, .05, 1.])
@pytest.mark.parametrize('tau', [1e-5, 1/365, .25, 1., 10.])
def test_integrated_variance_against_high_precision(a, tau):
    model = hull_white.HullWhite(flat_curve(), a, .01)
    expected = variance_reference(a, .01, tau)
    assert model.integrated_variance(0., tau) == pytest.approx(expected, rel=2e-12, abs=0)


@pytest.mark.parametrize('a', [0., .001, .05])
def test_short_step_simulation_has_the_right_integral_variance(a):
    model = hull_white.HullWhite(flat_curve(), a, .01)
    time = 1/365
    states, discounts = hull_white.simulate(model, np.array([time]), 2**17, 19)
    expected = variance_reference(a, .01, time)
    integral = -np.log(discounts[0]/model.curve.discount(time)) - expected/2
    assert np.var(integral, ddof=1) == pytest.approx(expected, rel=.02)
    assert np.cov(states[0], integral)[0, 1] > 0
    assert abs(integral.mean()) < 4*math.sqrt(expected/len(integral))


@pytest.mark.parametrize('kind', ['call', 'put'])
@pytest.mark.parametrize('volatility,maturity', [(0., 1.), (.2, 0.), (0., 0.)])
def test_all_european_pricers_handle_deterministic_limits(kind, volatility, maturity):
    market = Market(100., .05, .02, volatility)
    option = EuropeanOption(kind, 90., maturity)
    expected = max((1 if kind == 'call' else -1)
                   *(100*math.exp(-.02*maturity) - 90*math.exp(-.05*maturity)), 0)
    assert black_scholes.price(option, market) == pytest.approx(expected)
    assert finite_difference.price(option, market, 100, 100) == pytest.approx(expected)
    assert quadrature.price(option, market) == pytest.approx(expected)
    assert all(value == 0 for value in quadrature.sample_variances(option, market).values())
    for estimator in monte_carlo.ESTIMATORS:
        estimate = monte_carlo.price(option, market, 64, 7, estimator)
        assert estimate.value == pytest.approx(expected)
        assert estimate.standard_error == 0


def test_bootstrap_reprices_interleaved_and_shared_maturities():
    rate = .03
    deposits = {t: math.expm1(rate*t)/t for t in (.5, 1., 2.)}
    swaps = {t: math.expm1(rate) for t in (1., 3.)}
    recovered = curve.bootstrap(deposits, swaps)
    assert np.all(np.diff(recovered.times) > 0)
    for t, quote in deposits.items():
        assert curve.deposit_rate(recovered, t) == pytest.approx(quote, abs=1e-12)
    for t, quote in swaps.items():
        assert curve.swap_rate(recovered, 0., t, 1) == pytest.approx(quote, abs=1e-12)
    assert recovered.zero_rate(np.linspace(0, 3, 31)) == pytest.approx(rate, abs=1e-13)
    with pytest.raises(ValueError, match='Inconsistent'):
        curve.bootstrap(deposits, {1.: swaps[1.] + .001})


def test_invalid_curve_pillars_and_central_bumps_are_rejected():
    with pytest.raises(ValueError, match='strictly increasing'):
        curve.ZeroCurve(np.array([0., 2., 1.]), np.array([0., -.06, -.03]))
    option, market = EuropeanOption('call', 100., .001), Market(100., .05, .02, .2)
    with pytest.raises(ValueError, match='Central Greek bumps'):
        bump_and_revalue(black_scholes.price, option, market)
    with pytest.raises(ValueError, match='positive maturity and volatility'):
        black_scholes.greeks(EuropeanOption('call', 100., 0.), market)


def test_hull_white_zero_volatility_and_initial_fixing():
    model = hull_white.HullWhite(flat_curve(), 0., 0.)
    times = np.array([0., 1/365, 1.])
    states, discounts = hull_white.simulate(model, times, 16, 7)
    assert np.all(states == 0)
    assert discounts[:, 0] == pytest.approx(model.curve.discount(times))
    for product in (hull_white.Cap('cap', .02, 0., 2., 4),
                    hull_white.Swaption('payer', .02, 0., 2., 1)):
        analytic = hull_white.price(model, product)
        estimate = hull_white.monte_carlo(model, product, 16, 7)
        assert estimate.value == pytest.approx(analytic, abs=1e-14)
        assert estimate.standard_error < 1e-15


def test_zero_mean_reversion_prices_agree_with_simulation():
    model = hull_white.HullWhite(flat_curve(), 0., .01)
    for product in (hull_white.Cap('cap', .03, 1., 2., 4),
                    hull_white.Swaption('payer', .03, 1., 2., 1)):
        estimate = hull_white.monte_carlo(model, product, 2**17, 31)
        assert abs(estimate.value - hull_white.price(model, product)) < 4*estimate.standard_error
