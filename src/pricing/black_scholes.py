"""Black-Scholes prices and analytic Greeks of European options, exchange options and
forward-start straddles.

S is the spot, K the strike, T the maturity in years, r the continuously compounded rate,
q the continuous dividend yield (the foreign rate for a currency option) and sigma the
volatility. Greeks are derivatives per unit change; theta is taken in calendar time,
theta = -dV/dT, per year.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

from scipy.special import ndtr

SIGN = {'call': 1, 'put': -1}


@dataclass(frozen=True)
class Market:
    spot: float
    rate: float
    dividend_yield: float
    volatility: float

    def __post_init__(self) -> None:
        if not all(math.isfinite(x) for x in (
                self.spot, self.rate, self.dividend_yield, self.volatility)):
            raise ValueError('Market inputs must be finite')
        if self.spot <= 0 or self.volatility < 0:
            raise ValueError('Spot must be positive and volatility nonnegative')


@dataclass(frozen=True)
class EuropeanOption:
    kind: str
    strike: float
    maturity: float

    def __post_init__(self) -> None:
        if self.kind not in SIGN:
            raise ValueError('Option kind must be call or put')
        if not math.isfinite(self.strike) or self.strike <= 0:
            raise ValueError('Strike must be finite and positive')
        if not math.isfinite(self.maturity) or self.maturity < 0:
            raise ValueError('Maturity must be finite and nonnegative')


def price(option: EuropeanOption, market: Market) -> float:
    """V = omega (S exp(-qT) N(omega d1) - K exp(-rT) N(omega d2)), where omega is 1 for a call
    and -1 for a put. At expiry or zero volatility, use discounted intrinsic value."""
    if option.maturity == 0 or market.volatility == 0:
        return max(SIGN[option.kind]*(market.spot*math.exp(-market.dividend_yield*option.maturity)
                   - option.strike*math.exp(-market.rate*option.maturity)), 0.)
    omega, d1, d2, discounted_spot, discounted_strike = _terms(option, market)
    return float(omega*(discounted_spot*ndtr(omega*d1) - discounted_strike*ndtr(omega*d2)))


def greeks(option: EuropeanOption, market: Market) -> dict[str, float]:
    """Delta dV/dS, gamma d2V/dS2, vega dV/dsigma, rho dV/dr and theta -dV/dT.

    This smooth-interior API requires positive maturity and volatility; it does not assign
    derivatives at deterministic payoff kinks or one-sided derivatives at expiry.
    """
    if option.maturity == 0 or market.volatility == 0:
        raise ValueError('Analytic Greeks require positive maturity and volatility')
    omega, d1, d2, discounted_spot, discounted_strike = _terms(option, market)
    root_time = math.sqrt(option.maturity)
    density = math.exp(-d1*d1/2)/math.sqrt(2*math.pi)
    return {
        'delta': float(omega*discounted_spot/market.spot*ndtr(omega*d1)),
        'gamma': discounted_spot*density/(market.spot**2*market.volatility*root_time),
        'vega': discounted_spot*density*root_time,
        'rho': float(omega*option.maturity*discounted_strike*ndtr(omega*d2)),
        'theta': float(-discounted_spot*density*market.volatility/(2*root_time)
                       - omega*market.rate*discounted_strike*ndtr(omega*d2)
                       + omega*market.dividend_yield*discounted_spot*ndtr(omega*d1)),
    }


def exchange_option(first: Market, second: Market, maturity: float, correlation: float) -> float:
    """Right to exchange the second asset for the first at T (Margrabe 1978):

        S1 exp(-q1 T) N(d1) - S2 exp(-q2 T) N(d2),
        d1 = (ln(S1 exp(-q1 T) / (S2 exp(-q2 T))) + sigma^2 T / 2) / (sigma sqrt(T)),
        d2 = d1 - sigma sqrt(T),  sigma^2 = sigma1^2 + sigma2^2 - 2 rho sigma1 sigma2.

    The common rate cancels. Zero effective volatility gives discounted intrinsic value.
    """
    if not math.isfinite(maturity) or maturity < 0 or not -1 <= correlation <= 1:
        raise ValueError('Use nonnegative finite maturity and correlation in [-1, 1]')
    if first.rate != second.rate:
        raise ValueError('Exchange assets must share the same discount rate')
    volatility = math.sqrt((first.volatility - second.volatility)**2
                           + 2*(1 - correlation)*first.volatility*second.volatility)
    total_volatility = volatility*math.sqrt(maturity)
    discounted_first = first.spot*math.exp(-first.dividend_yield*maturity)
    discounted_second = second.spot*math.exp(-second.dividend_yield*maturity)
    if total_volatility == 0:
        return max(discounted_first - discounted_second, 0.)
    d1 = math.log(discounted_first/discounted_second)/total_volatility + total_volatility/2
    return float(discounted_first*ndtr(d1) - discounted_second*ndtr(d1 - total_volatility))


def forward_start_straddle(market: Market, start: float, maturity: float) -> float:
    """|S(T2) - S(T1)| paid at T2. At T1 it is worth S(T1) times a straddle with spot 1,
    strike 1 and maturity T2 - T1, so today it is worth S exp(-q T1) times that straddle."""
    if not (math.isfinite(start) and math.isfinite(maturity) and 0 <= start <= maturity):
        raise ValueError('Forward-start dates must satisfy 0 <= start <= maturity')
    unit, tenor = replace(market, spot=1.), maturity - start
    straddle = (price(EuropeanOption('call', 1., tenor), unit)
                + price(EuropeanOption('put', 1., tenor), unit))
    return market.spot*math.exp(-market.dividend_yield*start)*straddle


def _terms(option: EuropeanOption, market: Market) -> tuple[int, float, float, float, float]:
    """omega, d1 = (ln(S/K) + (r - q + sigma^2/2) T)/(sigma sqrt(T)), d2 = d1 - sigma sqrt(T),
    S exp(-qT) and K exp(-rT)."""
    total_volatility = market.volatility*math.sqrt(option.maturity)
    d1 = (math.log(market.spot/option.strike) + (market.rate - market.dividend_yield)
          * option.maturity)/total_volatility + total_volatility/2
    return (SIGN[option.kind], d1, d1 - total_volatility,
            market.spot*math.exp(-market.dividend_yield*option.maturity),
            option.strike*math.exp(-market.rate*option.maturity))
