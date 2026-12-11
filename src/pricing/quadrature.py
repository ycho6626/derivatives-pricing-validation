"""European option prices and Monte Carlo estimator variances by numerical integration.

With S_T = S exp((r - q - sigma^2/2) T + sigma sqrt(T) Z), any expectation of the payoff is
an integral against the standard normal density phi(z). Adaptive quadrature over |z| <= 12,
split where the payoff has its kink, gives the price and population sample variances.
The control reference uses the population coefficient, not the fitted finite-sample one.
"""

from __future__ import annotations

import math
from collections.abc import Callable

from scipy.integrate import quad

from pricing.black_scholes import SIGN, EuropeanOption, Market


def price(option: EuropeanOption, market: Market) -> float:
    """E[exp(-rT) max(omega (S_T - K), 0)]."""
    if option.maturity == 0 or market.volatility == 0:
        terminal = market.spot*math.exp((market.rate - market.dividend_yield)*option.maturity)
        return math.exp(-market.rate*option.maturity)*max(
            SIGN[option.kind]*(terminal - option.strike), 0.)
    discounted_payoff, _, expectation = _integrands(option, market)
    return expectation(discounted_payoff)


def sample_variances(option: EuropeanOption, market: Market) -> dict[str, float]:
    """Population variance of a sample, using the population-optimal control coefficient.

    A plain sample is the discounted payoff g(Z); an antithetic sample is (g(Z) + g(-Z))/2
    and costs two payoff evaluations; a control-variate sample is g(Z) - beta c(Z), with c the
    discounted terminal spot minus its mean and beta = Cov(g, c)/Var(c).
    """
    if option.maturity == 0 or market.volatility == 0:
        return {'plain': 0., 'antithetic': 0., 'control variate': 0.}
    discounted_payoff, control, expectation = _integrands(option, market)
    mean = expectation(discounted_payoff)
    plain = expectation(lambda z: discounted_payoff(z)**2) - mean**2
    mirrored = expectation(lambda z: discounted_payoff(z)*discounted_payoff(-z)) - mean**2
    covariance = expectation(lambda z: discounted_payoff(z)*control(z))
    return {'plain': plain, 'antithetic': (plain + mirrored)/2,
            'control variate': plain - covariance**2/expectation(lambda z: control(z)**2)}


def _integrands(option: EuropeanOption, market: Market) -> tuple[
        Callable[[float], float], Callable[[float], float],
        Callable[[Callable[[float], float]], float]]:
    """Discounted payoff g(z), centered discounted terminal spot c(z) and E[f(Z)]."""
    omega = SIGN[option.kind]
    log_drift = (market.rate - market.dividend_yield - market.volatility**2/2)*option.maturity
    total_volatility = market.volatility*math.sqrt(option.maturity)
    discount = math.exp(-market.rate*option.maturity)
    kink = (math.log(option.strike/market.spot) - log_drift)/total_volatility

    def discounted_payoff(z: float) -> float:
        terminal = market.spot*math.exp(log_drift + total_volatility*z)
        return discount*max(omega*(terminal - option.strike), 0.)

    def control(z: float) -> float:
        return (discount*market.spot*math.exp(log_drift + total_volatility*z)
                - market.spot*math.exp(-market.dividend_yield*option.maturity))

    def expectation(function: Callable[[float], float]) -> float:
        density = 1/math.sqrt(2*math.pi)
        return quad(lambda z: function(z)*density*math.exp(-z*z/2), -12, 12,
                    points=sorted({kink, -kink}), limit=200, epsabs=0, epsrel=1e-12)[0]

    return discounted_payoff, control, expectation
