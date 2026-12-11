"""Crank-Nicolson prices of European options under Black-Scholes.

In x = ln S and time to maturity tau the Black-Scholes equation has constant coefficients,
V_tau = (sigma^2/2) V_xx + nu V_x - r V with nu = r - q - sigma^2/2, and central differences
on a uniform grid centered on the spot discretize it in space. The payoff's kink at the strike
would spoil second-order convergence, so the initial values are cell averages of the payoff
(Pooley, Vetzal and Forsyth 2003) and four backward-Euler half steps precede Crank-Nicolson
(Rannacher 1984; Giles and Carter 2006).
"""

from __future__ import annotations

import math

import numpy as np
from scipy.linalg.lapack import dgttrf, dgttrs

from pricing.black_scholes import SIGN, EuropeanOption, Market


def log_half_width(option: EuropeanOption, market: Market, width: float = 6.) -> float:
    """Cover spot, strike and log-price drift, with width standard deviations of padding.

    The symmetric grid keeps today's spot on a node. The drift allowance covers the whole
    time interval; mesh refinement alone cannot remove an error from truncated boundaries.
    """
    if not math.isfinite(width) or width <= 0:
        raise ValueError('Domain width must be finite and positive')
    drift = market.rate - market.dividend_yield - market.volatility**2/2
    return (abs(math.log(option.strike/market.spot)) + abs(drift)*option.maturity
            + width*market.volatility*math.sqrt(option.maturity))


def price(option: EuropeanOption, market: Market, space_steps: int, time_steps: int,
          width: float = 6.) -> float:
    """Value at the spot on a grid with drift, strike and width sigma sqrt(T) padding.

    space_steps must be even so that the spot is a grid node. The boundaries carry the
    discounted intrinsic value max(omega (S exp(-q tau) - K exp(-r tau)), 0), exact up to
    terms that vanish as the width grows.
    """
    if (not isinstance(space_steps, int) or space_steps < 4 or space_steps % 2
            or not isinstance(time_steps, int) or time_steps < 2):
        raise ValueError('Use an even space_steps >= 4 and integer time_steps >= 2')
    half_width = log_half_width(option, market, width)
    omega, strike = SIGN[option.kind], option.strike
    rate, dividend_yield, volatility = market.rate, market.dividend_yield, market.volatility
    if option.maturity == 0 or volatility == 0:
        return max(omega*(market.spot*math.exp(-dividend_yield*option.maturity)
                         - strike*math.exp(-rate*option.maturity)), 0.)
    dx = 2*half_width/space_steps
    x = math.log(market.spot) + dx*(np.arange(space_steps + 1) - space_steps//2)

    # Cell averages of the payoff (omega (e^x - K))^+ over [x - dx/2, x + dx/2]
    lower, upper = x - dx/2, x + dx/2
    kink = np.clip(math.log(strike), lower, upper)
    start, end = (kink, upper) if omega == 1 else (lower, kink)
    values = omega*(np.exp(start)*np.expm1(end - start) - strike*(end - start))/dx

    # Interior operator (L V)_j = a V_{j-1} + b V_j + c V_{j+1}
    drift, diffusion = rate - dividend_yield - volatility**2/2, volatility**2/(2*dx**2)
    a, b, c = diffusion - drift/(2*dx), -2*diffusion - rate, diffusion + drift/(2*dx)

    # Theta scheme (1 - theta dtau L) V^{n+1} = (1 + (1 - theta) dtau L) V^n, with theta = 1
    # for the half steps and 1/2 afterwards; each matrix 1 - theta dtau L is factored once
    dtau = option.maturity/time_steps
    schedule = [(dtau/2, 1.)]*4 + [(dtau, .5)]*(time_steps - 2)
    interior = space_steps - 1
    factors = {(step, theta): dgttrf(np.full(interior - 1, -theta*step*a),
                                     np.full(interior, 1 - theta*step*b),
                                     np.full(interior - 1, -theta*step*c))[:5]
               for step, theta in set(schedule)}
    tau = 0.
    for step, theta in schedule:
        tau += step
        boundary = np.maximum(omega*(np.exp(x[[0, -1]] - dividend_yield*tau)
                                     - strike*math.exp(-rate*tau)), 0)
        rhs = values[1:-1] + (1 - theta)*step*(a*values[:-2] + b*values[1:-1] + c*values[2:])
        rhs[0] += theta*step*a*boundary[0]
        rhs[-1] += theta*step*c*boundary[1]
        values[1:-1] = dgttrs(*factors[step, theta], rhs)[0]
        values[[0, -1]] = boundary
    return float(values[space_steps//2])
