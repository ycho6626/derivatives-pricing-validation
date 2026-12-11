"""Run every validation check and print the README tables: python -m pricing."""

from __future__ import annotations

import math
import sys
import time

import numpy as np

from pricing import black_scholes, quadrature, transport
from pricing.black_scholes import EuropeanOption
from pricing.validation import (
    CHECKS,
    FORWARD_START,
    GRID_STEPS,
    MARKET,
    MARTINGALE_ATOMS,
    OPTIONS,
    PATH_COUNTS,
    finite_difference_convergence,
    martingale_hedges,
    martingale_problem,
    martingale_study,
    monte_carlo_convergence,
)


def readable(value: float) -> str:
    """Three significant digits from 0.01 to 1e4, otherwise e-notation with two, as in 1.1e-14."""
    if value == 0 or 1e-2 <= abs(value) < 1e4:
        return f'{value:.3g}'
    mantissa, exponent = f'{value:.1e}'.split('e')
    return f"{'1' if mantissa == '1.0' else mantissa}e{int(exponent)}"


def main() -> int:
    started = time.perf_counter()
    checks = [check for group in CHECKS for check in group()]
    print('| Method | Comparison | Measured | Tolerance |\n|---|---|---:|---:|')
    for check in checks:
        tolerance = (f'{readable(check.target)} ± {readable(check.tolerance)}' if check.target
                     else f'≤ {readable(check.tolerance)}')
        flag = '' if check.passed else ' **failed**'
        print(f'| {check.method} | {check.comparison} | {readable(check.measured)}{flag} '
              f'| {tolerance} |')

    convergence = monte_carlo_convergence(EuropeanOption('call', 100., 1.), replications=400)
    print('\n| Paths | ' + ' | '.join(f'RMSE, {name}' for name in convergence) + ' |')
    print('|---:|' + '---:|'*len(convergence))
    for index, paths in enumerate(PATH_COUNTS):
        print(f'| {paths:,} | ' + ' | '.join(f"{study['rmse'][index]:.4f}"
                                             for study in convergence.values()) + ' |')
    print('| 95% coverage | ' + ' | '.join(f"{study['coverage'].mean():.3f}"
                                           for study in convergence.values()) + ' |')

    print('\n| Option | Variance reduction, antithetic | Variance reduction, control variate |')
    print('|---|---:|---:|')
    for option in OPTIONS:
        variances = quadrature.sample_variances(option, MARKET)
        # Per payoff evaluation: an antithetic sample costs two evaluations
        print(f'| {option.kind}, $K$ = {option.strike:g} | '
              f"{variances['plain']/(2*variances['antithetic']):.2f} | "
              f"{variances['plain']/variances['control variate']:.2f} |")

    largest = np.abs(finite_difference_convergence()).max(axis=0)
    print('\n| Grid | Largest absolute error | Ratio to the next grid |\n|---:|---:|---:|')
    for index, steps in enumerate(GRID_STEPS):
        ratio = f'{largest[index]/largest[index + 1]:.2f}' if index + 1 < len(GRID_STEPS) else ''
        print(rf'| ${steps} \times {steps}$ | {readable(largest[index])} | {ratio} |')

    strike_date, maturity = FORWARD_START
    print('\n| Atoms per marginal | Lower bound | Upper bound |\n|---:|---:|---:|')
    for count, (lower, upper) in martingale_study().items():
        print(f'| {count} | {lower:.4f} | {upper:.4f} |')
    print(f'| Black-Scholes price | '
          f'{black_scholes.forward_start_straddle(MARKET, strike_date, maturity):.4f} | |')

    # Present values per straddle; option quantities are per share at strikes F(T) * atom
    first_atoms, second_atoms, _ = martingale_problem(MARTINGALE_ATOMS[-1])
    first_forward, second_forward = (
        MARKET.spot*math.exp((MARKET.rate - MARKET.dividend_yield)*t) for t in FORWARD_START)
    columns = {}
    for bound in ('upper', 'lower'):
        hedge = martingale_hedges()[bound]
        first_cash, first_slope, _ = transport.vanilla_portfolio(first_atoms, hedge.first_payoff)
        second_cash, _, _ = transport.vanilla_portfolio(second_atoms, hedge.second_payoff)
        deltas = (np.interp(np.array([80., 100., 120.])/first_forward, first_atoms, hedge.delta)
                  * math.exp(MARKET.rate*maturity)/second_forward)
        columns[bound] = [
            f'{first_cash + second_cash:.2f}',
            f'{hedge.first_payoff.mean() - first_cash:.2f}',
            f'{hedge.second_payoff.mean() - second_cash:.2f}',
            f'{first_slope*math.exp(MARKET.rate*strike_date)/first_forward:.2f}',
            ', '.join(f'{delta:.2f}' for delta in deltas),
            f'{hedge.value:.4f}']
    labels = ['Cash, present value', 'Options expiring at $T_1$, present value',
              'Options expiring at $T_2$, present value', 'Forward contracts expiring at $T_1$',
              'Forwards from $T_1$ to $T_2$ held when $S(T_1)$ = 80, 100, 120',
              'Total, present value']
    print('\n| Dual portfolio per straddle | Superhedge (upper bound) | Subhedge (lower bound) |')
    print('|---|---:|---:|')
    for index, label in enumerate(labels):
        print(f"| {label} | {columns['upper'][index]} | {columns['lower'][index]} |")

    print(f'\n{sum(check.passed for check in checks)} of {len(checks)} checks passed '
          f'in {time.perf_counter() - started:.0f} s')
    return 0 if all(check.passed for check in checks) else 1


if __name__ == '__main__':
    sys.exit(main())
