"""Parameter experiments and off-grid diagnostics; sampled errors are not certified bounds."""

from __future__ import annotations

import math
from functools import cache
from itertools import product

import numpy as np

from pricing import black_scholes, finite_difference, transport
from pricing.black_scholes import EuropeanOption, Market


def forward_straddle_problem(market: Market, start: float, maturity: float, count: int):
    """Mean-one forward-normalized marginals and the discounted straddle cost."""
    if not 0 < start < maturity or not math.isfinite(maturity) or market.volatility <= 0:
        raise ValueError('Transport studies require 0 < start < maturity and positive volatility')
    x, y = (transport.lognormal_atoms(1., market.volatility*math.sqrt(t), count)
            for t in (start, maturity))
    first_forward, second_forward = (
        market.spot*math.exp((market.rate - market.dividend_yield)*t) for t in (start, maturity))
    cost = math.exp(-market.rate*maturity)*np.abs(
        second_forward*y[None, :] - first_forward*x[:, None])
    return x, y, cost


@cache
def pde_stress(steps: int = 800) -> list[dict]:
    """162 contracts spanning negative rates, low/high volatility and short/long maturities.

    Strikes are 0.8, 1 and 1.2 times the forward; dividend yield is fixed at 2%. Errors are
    measured against the closed form. The Cartesian grid is specified before measurement.
    """
    rows = []
    for rate, volatility, maturity, moneyness, kind in product(
            (-.05, .05, .1), (.01, .2, .8), (1/365, 1., 5.), (.8, 1., 1.2), ('call', 'put')):
        market = Market(100., rate, .02, volatility)
        option = EuropeanOption(kind, 100*math.exp((rate - .02)*maturity)*moneyness, maturity)
        exact = black_scholes.price(option, market)
        value = finite_difference.price(option, market, steps, steps)
        rows.append(dict(rate=rate, volatility=volatility, maturity=maturity,
                         moneyness=moneyness, kind=kind, value=value, exact=exact,
                         absolute_error=abs(value - exact)))
    return rows


def hedge_diagnostics(first_atoms, second_atoms, cost, first_forward, second_forward, discount):
    """Measure grid feasibility, branching and one specified off-grid hedge extension.

    Interior samples include atom pairs, all interval midpoints and each payoff kink.
    Tail samples extend to half the smallest and twice the largest normalized atom.
    Maxima are sample maxima, not global guarantees or expected hedging losses.
    """
    x, y = first_atoms, second_atoms
    interior_x = np.sort(np.r_[x, (x[:-1] + x[1:])/2])
    interior_y = np.sort(np.r_[y, (y[:-1] + y[1:])/2])
    tail_x = np.r_[x[0]/2, interior_x, 2*x[-1]]
    tail_y = np.r_[y[0]/2, interior_y, 2*y[-1]]
    results = {}
    for bound, sign in (('upper', 1), ('lower', -1)):
        primal = transport.martingale_coupling(x, y, cost, bound)
        hedge = transport.martingale_hedge(x, y, cost, bound)

        def violation(xx, yy, hedge=hedge, sign=sign):
            payoff = discount*np.abs(second_forward*yy - first_forward*xx)
            hedge_value = transport.interpolated_hedge(hedge, x, y, xx, yy)
            return float(max(0., np.max(sign*(payoff - hedge_value))))

        kink_y = interior_x*first_forward/second_forward
        interior_mask = (kink_y >= y[0]) & (kink_y <= y[-1])
        interior = max(violation(interior_x[:, None], interior_y[None, :]),
                       violation(interior_x[interior_mask], kink_y[interior_mask]))
        p = primal.probabilities
        support = (p > 1e-10).sum(axis=1)
        unique, counts = np.unique(support, return_counts=True)
        grid_values = transport.interpolated_hedge(hedge, x, y, x[:, None], y[None, :])
        results[bound] = dict(
            value=primal.value, duality_gap=abs(primal.value - hedge.value),
            grid_violation=violation(x[:, None], y[None, :]), interior_violation=interior,
            tail_violation=max(violation(tail_x[:, None], tail_y[None, :]),
                               violation(interior_x, kink_y)),
            complementarity=abs(float(np.sum(p*(grid_values - cost)))),
            branches={int(k): int(v) for k, v in zip(unique, counts, strict=True)})
    return results
