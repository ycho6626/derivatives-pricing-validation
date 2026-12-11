"""Greeks by bump-and-revalue: central differences of any pricer's values.

A pricer is any function price(option, market) -> float. A Monte Carlo pricer keeps its
seed across the bumped revaluations, so they share random numbers and their difference
has small variance.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import replace

from pricing.black_scholes import EuropeanOption, Market

Pricer = Callable[[EuropeanOption, Market], float]


def bump_and_revalue(price: Pricer, option: EuropeanOption, market: Market,
                     spot_bump: float = .01, volatility_bump: float = .001,
                     rate_bump: float = 1e-4, time_bump: float = 1/365) -> dict[str, float]:
    """Delta and gamma from spot bumps of spot_bump * S, vega, rho and theta from the others.

    The defaults are one percent of the spot, a tenth of a volatility point, one basis point
    and one day. Theta bumps the maturity and changes sign, theta = -dV/dT.
    """
    if not all(math.isfinite(bump) and bump > 0 for bump in (
            spot_bump, volatility_bump, rate_bump, time_bump)):
        raise ValueError('Greek bumps must be finite and positive')
    if spot_bump >= 1 or volatility_bump >= market.volatility or time_bump >= option.maturity:
        raise ValueError('Central Greek bumps must remain inside the positive input domain')
    h = spot_bump*market.spot
    value = price(option, market)
    spot_up = price(option, replace(market, spot=market.spot + h))
    spot_down = price(option, replace(market, spot=market.spot - h))
    volatility_up = price(option, replace(market, volatility=market.volatility + volatility_bump))
    volatility_down = price(option, replace(market, volatility=market.volatility - volatility_bump))
    rate_up = price(option, replace(market, rate=market.rate + rate_bump))
    rate_down = price(option, replace(market, rate=market.rate - rate_bump))
    later = price(replace(option, maturity=option.maturity + time_bump), market)
    earlier = price(replace(option, maturity=option.maturity - time_bump), market)
    return {
        'delta': (spot_up - spot_down)/(2*h),
        'gamma': (spot_up - 2*value + spot_down)/h**2,
        'vega': (volatility_up - volatility_down)/(2*volatility_bump),
        'rho': (rate_up - rate_down)/(2*rate_bump),
        'theta': -(later - earlier)/(2*time_bump),
    }
