"""Closed-form prices against published values and limits."""

import math

import pytest

from pricing import black_scholes
from pricing.black_scholes import EuropeanOption, Market


def test_published_values():
    # Hull, Options, Futures, and Other Derivatives: S = 42, K = 40, r = 10%, sigma = 20%, T = 0.5
    hull = Market(spot=42., rate=.1, dividend_yield=0., volatility=.2)
    assert round(black_scholes.price(EuropeanOption('call', 40., .5), hull), 2) == 4.76
    assert round(black_scholes.price(EuropeanOption('put', 40., .5), hull), 2) == .81
    # Haug, The Complete Guide to Option Pricing Formulas: index put with dividend yield
    # (Merton 1973) and currency call with the foreign rate as q (Garman and Kohlhagen 1983)
    index = Market(spot=100., rate=.1, dividend_yield=.05, volatility=.2)
    assert round(black_scholes.price(EuropeanOption('put', 95., .5), index), 4) == 2.4648
    currency = Market(spot=1.56, rate=.06, dividend_yield=.08, volatility=.12)
    assert round(black_scholes.price(EuropeanOption('call', 1.6, .5), currency), 4) == .0291


def test_vanishing_volatility_leaves_discounted_forward_intrinsic_value():
    market = Market(spot=100., rate=.05, dividend_yield=.02, volatility=1e-8)
    forward_value = 100*math.exp(-.02) - 90*math.exp(-.05)
    assert black_scholes.price(EuropeanOption('call', 90., 1.), market) == pytest.approx(
        forward_value, abs=1e-12)
    assert black_scholes.price(EuropeanOption('put', 90., 1.), market) == pytest.approx(
        0., abs=1e-12)


def test_deep_in_the_money_call_behaves_like_the_forward():
    market = Market(spot=100., rate=.05, dividend_yield=.02, volatility=.2)
    greeks = black_scholes.greeks(EuropeanOption('call', 1., 1.), market)
    assert greeks['delta'] == pytest.approx(math.exp(-.02), abs=1e-14)
    assert greeks['gamma'] == pytest.approx(0., abs=1e-14)
    assert greeks['rho'] == pytest.approx(math.exp(-.05), abs=1e-12)
