"""Validation checks: each method against an independent one, with a stated tolerance.

`python -m pricing` prints the table of the README, and the tests require every check to
pass. Statistical checks measure errors in standard errors, numerical checks against the
accuracy expected of the method. Every random stream has a fixed seed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import cache

import numpy as np
from numpy.typing import NDArray
from scipy.integrate import quad
from scipy.special import ndtri

from pricing import (
    black_scholes,
    curve,
    finite_difference,
    hull_white,
    monte_carlo,
    quadrature,
    transport,
)
from pricing.black_scholes import EuropeanOption, Market
from pricing.greeks import Pricer, bump_and_revalue

MARKET = Market(spot=100., rate=.05, dividend_yield=.02, volatility=.2)
OPTIONS = tuple(EuropeanOption(kind, strike, 1.) for kind in ('call', 'put')
                for strike in (80., 100., 120.))
GREEKS = ('delta', 'gamma', 'vega', 'rho', 'theta')

# Illustrative quotes, not market data: simple deposit rates and annual par swap rates
DEPOSITS = {1/12: .0390, .25: .0385, .5: .0375, 1.: .0360}
SWAPS = {2.: .0345, 3.: .0340, 4.: .0342, 5.: .0345, 7.: .0355, 10.: .0370}

# Convergence studies: Monte Carlo paths and Crank-Nicolson space steps (equal time steps)
PATH_COUNTS = (2**10, 2**12, 2**14, 2**16)
GRID_STEPS = (100, 200, 400, 800, 1600)

# Transport bounds: the second asset of the exchange option, the forward-start dates T1 < T2
# and the numbers of atoms per marginal
EXCHANGE_SECOND = Market(spot=100., rate=.05, dividend_yield=.01, volatility=.3)
EXCHANGE_ATOMS = 200
FORWARD_START = (.5, 1.)
MARTINGALE_ATOMS = (50, 100, 200)


@dataclass(frozen=True)
class Check:
    method: str
    comparison: str
    measured: float
    target: float
    tolerance: float

    @property
    def passed(self) -> bool:
        return math.isfinite(self.measured) and abs(self.measured - self.target) <= self.tolerance


def closed_form_checks() -> list[Check]:
    """The reference itself: parity, numerical integration and the Greek formulas.

    Integration asks for 1e-12 relative accuracy, so prices up to 23 allow 1e-10. Bumps of
    1e-5 to 1e-4 leave central-difference truncation below 1e-7 of each Greek's largest
    value, inside 1e-6.
    """
    parity = 0.
    for call, put in zip(OPTIONS[:3], OPTIONS[3:], strict=True):
        forward_value = (MARKET.spot*math.exp(-MARKET.dividend_yield*call.maturity)
                         - call.strike*math.exp(-MARKET.rate*call.maturity))
        parity = max(parity, abs(black_scholes.price(call, MARKET)
                                 - black_scholes.price(put, MARKET) - forward_value))
    integration = max(abs(quadrature.price(option, MARKET) - black_scholes.price(option, MARKET))
                      for option in OPTIONS)
    greek_error = scaled_greek_error(black_scholes.price, spot_bump=1e-4, volatility_bump=1e-4,
                                     rate_bump=1e-5, time_bump=1e-5)
    return [
        Check('Closed form', 'Put-call parity $C - P = S e^{-qT} - K e^{-rT}$, absolute error',
              parity, 0, 1e-12),
        Check('Closed form', 'Numerical integration of the payoff against the lognormal '
              'density, absolute error', integration, 0, 1e-10),
        Check('Closed form', 'Analytic Greeks against bump-and-revalue of the closed form with '
              'bumps of 1e-5 to 1e-4, scaled error', greek_error, 0, 1e-6),
    ]


def monte_carlo_checks() -> list[Check]:
    """Prices, standard errors, convergence order, interval coverage and Greeks.

    Each tolerance is about four standard deviations of its statistic: four standard errors
    for prices and Greeks, whose errors from 64 repetitions follow Student's t with 63 degrees
    of freedom; 1% for standard errors, whose relative sampling error reaches 0.25% at 2^20
    paths for payoffs with kurtosis up to 26; 0.05 for slopes, whose standard error is 0.011
    with 400 runs per path count; and 0.02 for the coverage of 1,600 intervals, whose binomial
    standard deviation is 0.0054.
    """
    paths = 2**20
    seeds = iter(np.random.SeedSequence(1).spawn(len(OPTIONS)*len(monte_carlo.ESTIMATORS)))
    largest_z, largest_ratio_error = 0., 0.
    for option in OPTIONS:
        exact = black_scholes.price(option, MARKET)
        variances = quadrature.sample_variances(option, MARKET)
        for estimator in monte_carlo.ESTIMATORS:
            estimate = monte_carlo.price(option, MARKET, paths, next(seeds), estimator)
            samples = paths//2 if estimator == 'antithetic' else paths
            largest_z = max(largest_z, abs(estimate.value - exact)/estimate.standard_error)
            exact_error = math.sqrt(variances[estimator]/samples)
            largest_ratio_error = max(largest_ratio_error,
                                      abs(estimate.standard_error/exact_error - 1))

    convergence = monte_carlo_convergence(EuropeanOption('call', 100., 1.), replications=400)
    slopes = [np.polyfit(np.log(PATH_COUNTS), np.log(study['rmse']), 1)[0]
              for study in convergence.values()]
    coverages = [study['coverage'].mean() for study in convergence.values()]

    # Each repetition reuses one seed across its bumps; repetitions give the standard error
    repetitions, greek_paths, greek_z = 64, 2**15, 0.
    greek_seeds = iter(np.random.SeedSequence(2).spawn(len(OPTIONS)*repetitions))
    for option in OPTIONS:
        analytic = black_scholes.greeks(option, MARKET)
        numerical = [bump_and_revalue(_monte_carlo_pricer(greek_paths, next(greek_seeds)),
                                      option, MARKET) for _ in range(repetitions)]
        for greek in GREEKS:
            values = np.array([result[greek] for result in numerical])
            standard_error = values.std(ddof=1)/math.sqrt(repetitions)
            greek_z = max(greek_z, abs(values.mean() - analytic[greek])/standard_error)
    return [
        Check('Monte Carlo', 'Prices against the closed form, three estimators, $2^{20}$ paths, '
              'largest absolute error in standard errors', largest_z, 0, 4),
        Check('Monte Carlo', 'Standard errors against population reference values by numerical '
              'integration, largest relative error', largest_ratio_error, 0, .01),
        Check('Monte Carlo', 'Slope of log RMSE on log paths, $2^{10}$ to $2^{16}$ paths, '
              '400 runs each',
              max(slopes, key=lambda slope: abs(slope + .5)), -.5, .05),
        Check('Monte Carlo', 'Coverage of 95% confidence intervals in the same runs',
              max(coverages, key=lambda coverage: abs(coverage - .95)), .95, .02),
        Check('Monte Carlo', 'Bump-and-revalue Greeks with common random numbers against '
              r'analytic Greeks, $64 \times 2^{15}$ paths, largest absolute error in standard '
              'errors',
              greek_z, 0, 4),
    ]


def finite_difference_checks() -> list[Check]:
    """Accuracy, second-order convergence, domain width and Greeks of Crank-Nicolson.

    Second-order convergence predicts a quarter of the 800-step error on the finest grid, and
    1e-4 allows five times that; widening the domain may move prices by 1e-8, three orders of
    magnitude less. Bumps of 1% of the spot, a tenth of a volatility point, one basis point and
    one day leave truncation up to 1.5e-4 of each Greek's largest value, inside 1e-3 together
    with the grid error.
    """
    errors = finite_difference_convergence()
    slopes = [np.polyfit(np.log(GRID_STEPS), np.log(np.abs(row)), 1)[0] for row in errors]
    truncation = 0.
    for option in OPTIONS:
        # Widen the corrected domain by whole cells, preserving both dx and dt exactly.
        half_width = finite_difference.log_half_width(option, MARKET)
        dx = 2*half_width/600
        padding = MARKET.volatility*math.sqrt(option.maturity)
        wide_steps = 2*math.ceil((half_width + 4*padding)/dx)
        wide_padding = 6 + (wide_steps*dx/2 - half_width)/padding
        truncation = max(truncation, abs(
            finite_difference.price(option, MARKET, 600, 600)
            - finite_difference.price(option, MARKET, wide_steps, 600, width=wide_padding)))
    greek_error = scaled_greek_error(
        lambda option, market: finite_difference.price(option, market, 800, 800))
    return [
        Check('Crank-Nicolson', rf'Prices against the closed form, ${GRID_STEPS[-1]} \times '
              rf'{GRID_STEPS[-1]}$ grid, absolute error', np.abs(errors[:, -1]).max(), 0, 1e-4),
        Check('Crank-Nicolson', f'Slope of log error on log grid size, {GRID_STEPS[0]} to '
              f'{GRID_STEPS[-1]} steps', max(slopes, key=lambda slope: abs(slope + 2)), -2, .05),
        Check('Crank-Nicolson', 'Domain padding 6 against at least 10 standard deviations at '
              'equal spacing, absolute difference', truncation, 0, 1e-8),
        Check('Crank-Nicolson', r'Bump-and-revalue Greeks against analytic Greeks, '
              r'$800 \times 800$ grid, scaled error', greek_error, 0, 1e-3),
    ]


def curve_checks() -> list[Check]:
    """Exact repricing of the quotes and recovery of a known curve."""
    zero_curve = curve.bootstrap(DEPOSITS, SWAPS)
    repricing = max([abs(curve.deposit_rate(zero_curve, t) - rate) for t, rate in DEPOSITS.items()]
                    + [abs(curve.swap_rate(zero_curve, 0., t, 1) - rate)
                       for t, rate in SWAPS.items()])

    # Nelson-Siegel zero rates; with a swap every year, every payment date is a pillar
    def discount(t: NDArray[np.float64]) -> NDArray[np.float64]:
        decay = (1 - np.exp(-t/2))/(t/2)
        return np.exp(-(.04 - .005*decay + .01*(decay - np.exp(-t/2)))*t)

    deposits = {t: float((1/discount(np.array(t)) - 1)/t) for t in (1/12, .25, .5, 1.)}
    swaps = {float(n): float((1 - discount(np.array(n)))/discount(np.arange(1., n + 1)).sum())
             for n in range(2, 11)}
    recovered = curve.bootstrap(deposits, swaps)
    recovery = np.abs(recovered.discount(recovered.times[1:]) - discount(recovered.times[1:])).max()
    return [
        Check('Zero curve', 'Repricing of the deposit and swap quotes, absolute rate error',
              repricing, 0, 1e-12),
        Check('Zero curve', 'Recovery of Nelson-Siegel discount factors at quoted pillars, '
              'absolute discount-factor error', float(recovery), 0, 1e-12),
    ]


def hull_white_checks() -> list[Check]:
    """Closed forms against exact simulation, on the curve bootstrapped from the quotes."""
    zero_curve = curve.bootstrap(DEPOSITS, SWAPS)
    model = hull_white.HullWhite(zero_curve, mean_reversion=.05, volatility=.01)
    paths = 2**19

    # E[D(0, T)] = P(0, T) and E[D(0, T) P(T, 10)] = P(0, 10)
    times = np.array([1., 2., 5., 9.])
    states, discounts = hull_white.simulate(model, times, paths, np.random.SeedSequence(3))
    curve_z = 0.
    for t, state, discount in zip(times, states, discounts, strict=True):
        for samples, exact in ((discount, zero_curve.discount(t)),
                               (discount*model.bond(t, 10., state), zero_curve.discount(10.))):
            curve_z = max(curve_z, abs(samples.mean() - exact)
                          / (samples.std(ddof=1)/math.sqrt(paths)))

    caps = [hull_white.Cap(kind, strike, 1., 5., 4) for kind in ('cap', 'floor')
            for strike in (.03, .04)]
    swaptions = [hull_white.Swaption(kind, curve.swap_rate(zero_curve, expiry, expiry + 5., 1),
                                     expiry, 5., 1)
                 for kind in ('payer', 'receiver') for expiry in (1., 2., 5.)]
    seeds = iter(np.random.SeedSequence(4).spawn(len(caps) + len(swaptions)))
    simulation_z = {'caps': 0., 'swaptions': 0.}
    for group, products in (('caps', caps), ('swaptions', swaptions)):
        for product in products:
            estimate = hull_white.monte_carlo(model, product, paths, next(seeds))
            simulation_z[group] = max(simulation_z[group],
                                      abs(estimate.value - hull_white.price(model, product))
                                      / estimate.standard_error)

    # Cap - floor is a payer swap from 1 to 5 years; payer - receiver a forward payer swap
    parity = 0.
    for strike in (.03, .04):
        swap = (zero_curve.discount(1.) - zero_curve.discount(5.)
                - strike/4*zero_curve.discount(curve.payment_times(1., 5., 4)).sum())
        cap, floor = (hull_white.price(model, hull_white.Cap(kind, strike, 1., 5., 4))
                      for kind in ('cap', 'floor'))
        parity = max(parity, abs(cap - floor - swap))
    for expiry in (1., 2., 5.):
        swap = (zero_curve.discount(expiry) - zero_curve.discount(expiry + 5.)
                - .035*zero_curve.discount(curve.payment_times(expiry, expiry + 5., 1)).sum())
        payer, receiver = (hull_white.price(model, hull_white.Swaption(kind, .035, expiry, 5., 1))
                           for kind in ('payer', 'receiver'))
        parity = max(parity, abs(payer - receiver - swap))
    return [
        Check('Hull-White', 'Simulated discount factors and forward bond prices against the '
              'curve, largest absolute error in standard errors', curve_z, 0, 4),
        Check('Hull-White', 'Caps and floors, closed form against simulation, largest absolute '
              'error in standard errors', simulation_z['caps'], 0, 4),
        Check('Hull-White', 'Swaptions, Jamshidian decomposition against simulation, largest '
              'absolute error in standard errors', simulation_z['swaptions'], 0, 4),
        Check('Hull-White', 'Cap - floor and payer - receiver against the swap values, '
              'absolute error', parity, 0, 1e-12),
    ]


def exchange_option_checks() -> list[Check]:
    """Bounds on (S1 - S2)^+ over all couplings of the two lognormal marginals at T = 1.

    LP optima are vertices after crossover, exact up to rounding, so comparisons between
    optima allow 1e-9 and the integration 1e-10 as in the closed-form checks. The LP against
    Margrabe allows the discretization error of _sign_change_bound.
    """
    first, second = MARKET, EXCHANGE_SECOND
    count, discount = EXCHANGE_ATOMS, math.exp(-MARKET.rate)
    first_atoms, second_atoms = (
        transport.lognormal_atoms(market.spot*math.exp(market.rate - market.dividend_yield),
                                  market.volatility, count) for market in (first, second))
    cost = discount*np.maximum(first_atoms[:, None] - second_atoms[None, :], 0)
    lower, upper = transport.coupling_bounds(cost)
    comonotone, countermonotone = cost.diagonal().mean(), cost[::-1].diagonal().mean()
    lower_exact, upper_exact = (black_scholes.exchange_option(first, second, 1., correlation)
                                for correlation in (1., -1.))
    quantile_couplings = transport.exchange_couplings(first, second, 1.)
    return [
        Check('Optimal transport', 'Exchange option: LP bounds over all couplings against the '
              f'comonotone and countermonotone couplings of the same {count} atoms, absolute error',
              max(abs(lower - comonotone), abs(upper - countermonotone)), 0, 1e-9),
        Check('Optimal transport', 'Exchange option: quantile-function couplings of the lognormal '
              'marginals against Margrabe at correlation +1 and -1, absolute error',
              max(abs(quantile_couplings[0] - lower_exact),
                  abs(quantile_couplings[1] - upper_exact)), 0, 1e-10),
        Check('Optimal transport', f'Exchange option: LP lower bound against Margrabe at '
              f'correlation +1, {count} atoms, absolute error', abs(lower - lower_exact), 0,
              _sign_change_bound(first, second, count, 1)),
        Check('Optimal transport', f'Exchange option: LP upper bound against Margrabe at '
              f'correlation -1, {count} atoms, absolute error', abs(upper - upper_exact), 0,
              _sign_change_bound(first, second, count, -1)),
    ]


def martingale_transport_checks() -> list[Check]:
    """Bounds on the forward-start straddle |S(T2) - S(T1)| over martingale couplings.

    Convex order holds exactly up to rounding (1e-12), and LP optima and dual feasibility are
    exact at vertices (1e-9). The Black-Scholes price passes when its position between the
    bounds lies in [0, 1]. The bounds count as settled when doubling the atoms at least halves
    their change, as first-order convergence in the number of atoms would; no theorem gives
    the rate.
    """
    bounds = martingale_study()
    finest = MARTINGALE_ATOMS[-1]
    first_atoms, second_atoms, cost = martingale_problem(finest)

    # Equal means and C_T1(k) <= C_T2(k) at every atom k are convex order for discrete laws
    strikes = np.concatenate([first_atoms, second_atoms])
    calls = [np.maximum(atoms[None, :] - strikes[:, None], 0).mean(axis=1)
             for atoms in (first_atoms, second_atoms)]
    convex_order = max(abs(first_atoms.mean() - second_atoms.mean()),
                       np.max(calls[0] - calls[1]), 0.)

    hedges = martingale_hedges()
    duality = max(abs(bounds[finest][0] - hedges['lower'].value),
                  abs(bounds[finest][1] - hedges['upper'].value))
    shortfall = 0.
    for bound, sign in (('upper', 1), ('lower', -1)):
        hedge = hedges[bound]
        payoff = (hedge.first_payoff[:, None] + hedge.second_payoff[None, :]
                  + hedge.delta[:, None]*(second_atoms[None, :] - first_atoms[:, None]))
        shortfall = max(shortfall, np.max(sign*(cost - payoff)))

    lower, upper = bounds[finest]
    black_scholes_price = black_scholes.forward_start_straddle(MARKET, *FORWARD_START)
    changes = [np.subtract(bounds[MARTINGALE_ATOMS[k + 1]], bounds[MARTINGALE_ATOMS[k]])
               for k in range(len(MARTINGALE_ATOMS) - 1)]
    settling = np.max(np.abs(changes[-1]/changes[-2]))
    return [
        Check('Martingale transport', f'Forward-start straddle: discretized marginals at $T_1$ '
              f'and $T_2$ in convex order, largest violation over the {2*finest} atoms',
              convex_order, 0, 1e-12),
        Check('Martingale transport', 'Forward-start straddle: primal against dual LP, lower and '
              'upper bound, absolute difference', duality, 0, 1e-9),
        Check('Martingale transport', 'Forward-start straddle: dual portfolios against the payoff '
              f'on all ${finest}^2$ grid pairs, largest shortfall', shortfall, 0, 1e-9),
        Check('Martingale transport', 'Forward-start straddle: Black-Scholes price within the '
              'bounds, position from lower (0) to upper (1)',
              (black_scholes_price - lower)/(upper - lower), .5, .5),
        Check('Martingale transport', f'Forward-start straddle: change of the bounds from '
              f'{MARTINGALE_ATOMS[1]} to {finest} atoms over the change from '
              f'{MARTINGALE_ATOMS[0]} to {MARTINGALE_ATOMS[1]}, largest ratio', float(settling),
              0, .5),
    ]


def robustness_checks() -> list[Check]:
    """Parameter coverage and limiting regimes omitted by the original benchmark.

    PDE prices allow 2e-5 of spot on a 3200-step grid (0.002 at spot 100), a separate
    accuracy requirement from convergence slopes. Variances allow 1e-11 relative error
    against adaptive integration, whose requested relative error is 1e-12. Bootstrap
    repricing and the primal constraint/complementarity residuals allow 1e-12 and 1e-9.
    These are regression tolerances, not uniform error guarantees over all valid inputs.
    """
    from pricing.studies import pde_stress

    stress_error = max(row['absolute_error']/100 for row in pde_stress(3200))
    zero_curve = curve.bootstrap({.5: math.expm1(.015)/.5, 1.: math.expm1(.03),
                                 2.: math.expm1(.06)/2}, {1.: math.expm1(.03), 3.: math.expm1(.03)})
    repricing = max(abs(curve.deposit_rate(zero_curve, 2.) - math.expm1(.06)/2),
                    abs(curve.swap_rate(zero_curve, 0., 3., 1) - math.expm1(.03)))
    variance_error = 0.
    for a in (0., 1e-8, 1e-5, .001, .05, 1.):
        model = hull_white.HullWhite(zero_curve, a, .01)
        for tau in (1e-5, 1/365, .25, 1., 10.):
            # Integrate the squared OU noise kernel on a unit interval, independently of V.
            reference = .01**2*tau**3*quad(
                lambda u, a=a, tau=tau: (u if a == 0 else -math.expm1(-a*tau*u)/(a*tau))**2,
                0, 1, epsabs=0, epsrel=1e-12)[0]
            variance_error = max(variance_error,
                                 abs(model.integrated_variance(0., tau)/reference - 1))
    x, y, cost = martingale_problem(MARTINGALE_ATOMS[-1])
    coupling = transport.martingale_coupling(x, y, cost, 'upper')
    p = coupling.probabilities
    hedge = martingale_hedges()['upper']
    slack = transport.interpolated_hedge(hedge, x, y, x[:, None], y[None, :]) - cost
    residual = max(np.max(abs(p.sum(axis=0) - 1/len(x))),
                   np.max(abs(p.sum(axis=1) - 1/len(x))),
                   np.max(abs((p*(y[None, :] - x[:, None])).sum(axis=1))),
                   abs(np.sum(p*slack)))
    return [
        Check('Robustness', 'PDE stress grid: 162 options, 3200 steps, '
              'largest absolute error / spot',
              stress_error, 0, 2e-5),
        Check('Robustness', 'Hull-White integrated variance: 30 regimes against quadrature, '
              'relative error', variance_error, 0, 1e-11),
        Check('Robustness', 'Interleaved deposit/swap maturities, absolute repricing error',
              repricing, 0, 1e-12),
        Check('Robustness', 'Martingale primal constraints and complementary slackness, '
              'largest residual', float(residual), 0, 1e-9),
    ]


CHECKS = (closed_form_checks, monte_carlo_checks, finite_difference_checks, curve_checks,
          hull_white_checks, exchange_option_checks, martingale_transport_checks, robustness_checks)


def scaled_greek_error(price: Pricer, **bumps: float) -> float:
    """Largest |bump-and-revalue - analytic| over the options, each Greek divided by its
    largest analytic value over the options."""
    analytic = [black_scholes.greeks(option, MARKET) for option in OPTIONS]
    numerical = [bump_and_revalue(price, option, MARKET, **bumps) for option in OPTIONS]
    return max(max(abs(n[greek] - a[greek]) for n, a in zip(numerical, analytic, strict=True))
               / max(abs(a[greek]) for a in analytic) for greek in GREEKS)


@cache
def monte_carlo_convergence(option: EuropeanOption, replications: int
                            ) -> dict[str, dict[str, NDArray[np.float64]]]:
    """RMSE against the closed form and coverage of 95% intervals at each path count."""
    exact = black_scholes.price(option, MARKET)
    seeds = iter(np.random.SeedSequence(5).spawn(
        len(monte_carlo.ESTIMATORS)*len(PATH_COUNTS)*replications))
    studies = {}
    for estimator in monte_carlo.ESTIMATORS:
        rmse, coverage = [], []
        for paths in PATH_COUNTS:
            estimates = [monte_carlo.price(option, MARKET, paths, next(seeds), estimator)
                         for _ in range(replications)]
            errors = np.array([estimate.value - exact for estimate in estimates])
            standard_errors = np.array([estimate.standard_error for estimate in estimates])
            rmse.append(math.sqrt(np.mean(errors**2)))
            coverage.append(np.mean(np.abs(errors) <= 1.959964*standard_errors))
        studies[estimator] = {'rmse': np.array(rmse), 'coverage': np.array(coverage)}
    return studies


@cache
def finite_difference_convergence() -> NDArray[np.float64]:
    """Errors against the closed form, one row per option and one column per grid size."""
    return np.array([[finite_difference.price(option, MARKET, steps, steps)
                      - black_scholes.price(option, MARKET) for steps in GRID_STEPS]
                     for option in OPTIONS])


@cache
def martingale_problem(count: int) -> tuple[NDArray[np.float64], NDArray[np.float64],
                                            NDArray[np.float64]]:
    """Atoms of X = S(T1)/F(T1) and Y = S(T2)/F(T2), both of mean 1, and the present value
    exp(-r T2) |F(T2) Y - F(T1) X| of the straddle on the grid, F(t) = S exp((r - q) t)."""
    start, maturity = FORWARD_START
    first_atoms, second_atoms = (
        transport.lognormal_atoms(1., MARKET.volatility*math.sqrt(t), count)
        for t in (start, maturity))
    first_forward, second_forward = (
        MARKET.spot*math.exp((MARKET.rate - MARKET.dividend_yield)*t) for t in (start, maturity))
    cost = math.exp(-MARKET.rate*maturity)*np.abs(second_forward*second_atoms[None, :]
                                                  - first_forward*first_atoms[:, None])
    return first_atoms, second_atoms, cost


@cache
def martingale_study() -> dict[int, tuple[float, float]]:
    """Lower and upper bound of the forward-start straddle for each number of atoms."""
    return {count: transport.martingale_bounds(*martingale_problem(count))
            for count in MARTINGALE_ATOMS}


@cache
def martingale_hedges() -> dict[str, transport.Hedge]:
    """Dual portfolios of both bounds on the finest grid."""
    problem = martingale_problem(MARTINGALE_ATOMS[-1])
    return {bound: transport.martingale_hedge(*problem, bound) for bound in ('lower', 'upper')}


def _sign_change_bound(first: Market, second: Market, count: int, orientation: int) -> float:
    """Largest discretization error of a monotone coupling of conditional-mean atoms at T = 1.

    The payoff is linear in (S1, S2) on either side of S1 = S2, so replacing a bin by its
    conditional means is exact wherever g(u) = q1(u) - q2(u) (q2(1 - u) for the
    countermonotone coupling, orientation -1) keeps its sign. In the one bin where g changes
    sign, the error is at most a quarter of the range of g there, times the bin's
    probability 1/n. With z = N^-1(u), q_i(u) is the median S_i exp(r - q_i - sigma_i^2/2)
    times exp(sigma_i z).
    """
    medians = [market.spot*math.exp(market.rate - market.dividend_yield - market.volatility**2/2)
               for market in (first, second)]
    z = ndtri(np.arange(1, count)/count)
    gap = (medians[0]*np.exp(first.volatility*z)
           - medians[1]*np.exp(orientation*second.volatility*z))
    edge = int(np.flatnonzero(np.diff(np.sign(gap)))[0])
    return math.exp(-first.rate)*abs(gap[edge + 1] - gap[edge])/(4*count)


def _monte_carlo_pricer(paths: int, seed: np.random.SeedSequence) -> Pricer:
    return lambda option, market: monte_carlo.price(option, market, paths, seed).value
