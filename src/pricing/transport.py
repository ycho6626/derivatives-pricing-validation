"""Model-free price bounds by optimal transport, solved as linear programs with HiGHS.

Vanilla options at one maturity fix the risk-neutral law of the price there (Breeden and
Litzenberger 1978) but not the joint law of two prices. A payoff c of two prices then lies
between the smallest and the largest E[c] over couplings with the given marginals, or over
martingale couplings when the prices are one asset at two dates (Beiglböck, Henry-Labordère
and Penkner 2013). Each marginal becomes the conditional means of n equally likely quantile
bins. This keeps the mean, and for two marginals in convex order it keeps the order: the top
k atoms sum to n times the integral of the quantile function above 1 - k/n, so the integrals
that order the continuous marginals order the discrete ones by majorization.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy import sparse
from scipy.integrate import quad
from scipy.optimize import linprog
from scipy.special import ndtr, ndtri

from pricing.black_scholes import Market


def lognormal_atoms(mean: float, total_volatility: float, count: int) -> NDArray[np.float64]:
    """Conditional means of `count` equally likely quantile bins of a lognormal law.

    With log standard deviation s and bin edges z_i = N^-1(i/count), the mean over bin i is
    count * mean * (N(z_i - s) - N(z_{i-1} - s)).
    """
    if (not math.isfinite(mean) or mean <= 0 or not math.isfinite(total_volatility)
            or total_volatility < 0 or not isinstance(count, int) or count < 1):
        raise ValueError('Use positive finite mean, nonnegative volatility and integer count >= 1')
    if total_volatility == 0:
        return np.full(count, mean)
    edges = ndtri(np.arange(count + 1)/count)
    return count*mean*(ndtr(edges[1:] - total_volatility) - ndtr(edges[:-1] - total_volatility))


def exchange_couplings(first: Market, second: Market, maturity: float) -> tuple[float, float]:
    """exp(-rT) E[(S1 - S2)^+] under the comonotone coupling (q1(U), q2(U)) and the
    countermonotone coupling (q1(U), q2(1 - U)) of the lognormal marginals, U uniform.

    With U = N(Z) and total volatilities s_i = sigma_i sqrt(T), q_i(U) = F_i exp(-s_i^2/2
    + s_i Z); the integral over Z is split where S1 - S2 changes sign.
    """
    if not math.isfinite(maturity) or maturity < 0 or first.rate != second.rate:
        raise ValueError('Use a finite nonnegative maturity and a common discount rate')
    forwards = [market.spot*math.exp((market.rate - market.dividend_yield)*maturity)
                for market in (first, second)]
    total_volatilities = [market.volatility*math.sqrt(maturity) for market in (first, second)]
    values = []
    for orientation in (1, -1):
        if total_volatilities[0] == orientation*total_volatilities[1]:
            # Proportional quantile functions never cross (including two point masses).
            values.append(math.exp(-first.rate*maturity)*max(forwards[0] - forwards[1], 0.))
            continue
        def payoff(z: float, orientation: int = orientation) -> float:
            difference = (forwards[0]*math.exp(total_volatilities[0]*(z - total_volatilities[0]/2))
                          - forwards[1]*math.exp(orientation*total_volatilities[1]*z
                                                 - total_volatilities[1]**2/2))
            return max(difference, 0.)*math.exp(-z*z/2)/math.sqrt(2*math.pi)

        crossing = ((math.log(forwards[1]/forwards[0])
                     + (total_volatilities[0]**2 - total_volatilities[1]**2)/2)
                    / (total_volatilities[0] - orientation*total_volatilities[1]))
        values.append(math.exp(-first.rate*maturity)
                      * quad(payoff, -12, 12, points=[crossing], limit=200, epsabs=0,
                             epsrel=1e-13)[0])
    return values[0], values[1]


def coupling_bounds(cost: NDArray[np.float64]) -> tuple[float, float]:
    """Smallest and largest sum_ij P_ij c_ij over couplings P of two uniform marginals of n
    atoms."""
    count = len(cost)
    rows = sparse.kron(sparse.eye(count), np.ones((1, count)))
    columns = sparse.kron(np.ones((1, count)), sparse.eye(count))
    constraints = sparse.vstack([rows, columns]).tocsr()
    marginals = np.full(2*count, 1/count)
    return (_solve(cost.ravel(), equalities=(constraints, marginals)).fun,
            -_solve(-cost.ravel(), equalities=(constraints, marginals)).fun)


def martingale_bounds(first_atoms: NDArray[np.float64], second_atoms: NDArray[np.float64],
                      cost: NDArray[np.float64]) -> tuple[float, float]:
    """Smallest and largest sum_ij P_ij c_ij over martingale couplings: uniform marginals on
    the atoms x_i and y_j, and sum_j P_ij (y_j - x_i) = 0 for every i, so E[Y | X] = X."""
    return tuple(martingale_coupling(first_atoms, second_atoms, cost, bound).value
                 for bound in ('lower', 'upper'))


@dataclass(frozen=True)
class Coupling:
    """An extremal value and its joint probability matrix, retained for support diagnostics."""

    value: float
    probabilities: NDArray[np.float64]


def martingale_coupling(first_atoms: NDArray[np.float64], second_atoms: NDArray[np.float64],
                        cost: NDArray[np.float64], bound: str) -> Coupling:
    """Solve one martingale primal LP and retain the optimizer, not just its objective."""
    count = len(first_atoms)
    if (count < 1 or second_atoms.shape != (count,) or cost.shape != (count, count)
            or not all(np.all(np.isfinite(a)) for a in (first_atoms, second_atoms, cost))):
        raise ValueError('Use finite equally sized atom vectors and a matching square cost matrix')
    rows = sparse.kron(sparse.eye(count), np.ones((1, count)))
    columns = sparse.kron(np.ones((1, count)), sparse.eye(count))
    martingale = (sparse.kron(sparse.eye(count), second_atoms[None, :])
                  - sparse.diags(first_atoms) @ rows)
    constraints = sparse.vstack([rows, columns, martingale]).tocsr()
    targets = np.concatenate([np.full(2*count, 1/count), np.zeros(count)])
    sign = {'lower': 1, 'upper': -1}[bound]
    result = _solve(sign*cost.ravel(), equalities=(constraints, targets))
    return Coupling(sign*result.fun, result.x.reshape(count, count))


@dataclass(frozen=True)
class Hedge:
    """phi(X) + psi(Y) + h(X)(Y - X): static payoffs at both dates and a position h taken at
    the first date in the martingale Y - X, worth the means of phi and psi."""

    value: float
    first_payoff: NDArray[np.float64]
    second_payoff: NDArray[np.float64]
    delta: NDArray[np.float64]


def martingale_hedge(first_atoms: NDArray[np.float64], second_atoms: NDArray[np.float64],
                     cost: NDArray[np.float64], bound: str) -> Hedge:
    """Dual linear program: the cheapest phi, psi, h with
    phi(x_i) + psi(y_j) + h(x_i)(y_j - x_i) >= c_ij at every pair for the upper bound, or the
    dearest with <= for the lower bound.

    Cash can move between phi and psi, and a position beta X between phi and psi + h, without
    changing the hedge; the solution is normalized to phi(1) = 0 and psi'(1) = 0 at the common
    mean 1.
    """
    for atoms in (first_atoms, second_atoms):
        if (len(atoms) < 2 or np.any(np.diff(atoms) <= 0)
                or not atoms[0] < 1 < atoms[-1] or not np.isclose(atoms.mean(), 1., atol=1e-12,
                                                                           rtol=0)):
            raise ValueError('Hedge normalization requires strictly increasing atoms with mean one')
    count = len(first_atoms)
    i, j = np.divmod(np.arange(count*count), count)
    constraints = sparse.csr_matrix(
        (np.concatenate([np.ones(2*count*count), second_atoms[j] - first_atoms[i]]),
         (np.tile(np.arange(count*count), 3), np.concatenate([i, count + j, 2*count + i]))),
        shape=(count*count, 3*count))
    sign = {'upper': 1, 'lower': -1}[bound]
    prices = np.concatenate([np.full(2*count, 1/count), np.zeros(count)])
    result = _solve(sign*prices, inequalities=(-sign*constraints, -sign*cost.ravel()))
    first_payoff, second_payoff, delta = np.split(result.x, 3)

    above = np.searchsorted(second_atoms, 1.)
    beta = -((second_payoff[above] - second_payoff[above - 1])
             / (second_atoms[above] - second_atoms[above - 1]))
    first_payoff, second_payoff, delta = (first_payoff - beta*first_atoms,
                                          second_payoff + beta*second_atoms, delta - beta)
    cash = np.interp(1., first_atoms, first_payoff)
    return Hedge(sign*result.fun, first_payoff - cash, second_payoff + cash, delta)


def vanilla_portfolio(atoms: NDArray[np.float64], payoff: NDArray[np.float64]
                      ) -> tuple[float, float, NDArray[np.float64]]:
    """Cash, forward and option quantities reproducing a payoff on the atoms (Carr and Madan
    1998):

        f(z) = f(1) + f'(1)(z - 1) + sum_{z_k < 1} w_k (z_k - z)^+ + sum_{z_k > 1} w_k (z - z_k)^+,

    w_k the change of slope at the interior atom z_k of the piecewise-linear interpolation."""
    slopes = np.diff(payoff)/np.diff(atoms)
    segment = np.searchsorted(atoms, 1.) - 1
    return float(np.interp(1., atoms, payoff)), float(slopes[segment]), np.diff(slopes)


def interpolated_hedge(hedge: Hedge, first_atoms: NDArray[np.float64],
                       second_atoms: NDArray[np.float64], first: NDArray[np.float64],
                       second: NDArray[np.float64]) -> NDArray[np.float64]:
    """Evaluate one explicit off-grid extension; it is not a certified sub/superhedge.

    Static payoffs are piecewise linear with linear tails, as in vanilla_portfolio. Dynamic
    positions interpolate linearly and stay constant beyond the outer first-date atoms.
    Inputs broadcast, so first[:, None], second[None, :] evaluates a Cartesian grid.
    """
    def static(atoms, payoff, points):
        values = np.interp(points, atoms, payoff)
        left = payoff[0] + (points - atoms[0])*(payoff[1] - payoff[0])/(atoms[1] - atoms[0])
        right = payoff[-1] + (points - atoms[-1])*(payoff[-1] - payoff[-2])/(atoms[-1] - atoms[-2])
        return np.where(points < atoms[0], left, np.where(points > atoms[-1], right, values))

    first, second = np.asarray(first), np.asarray(second)
    return (static(first_atoms, hedge.first_payoff, first)
            + static(second_atoms, hedge.second_payoff, second)
            + np.interp(first, first_atoms, hedge.delta)*(second - first))


def _solve(objective: NDArray[np.float64], equalities: tuple | None = None,
           inequalities: tuple | None = None):
    """HiGHS interior point with crossover to a vertex: equalities A x = b with x >= 0, or
    inequalities A x <= b with x free."""
    if equalities is not None:
        result = linprog(objective, A_eq=equalities[0], b_eq=equalities[1], bounds=(0, None),
                         method='highs-ipm')
    else:
        result = linprog(objective, A_ub=inequalities[0], b_ub=inequalities[1],
                         bounds=(None, None), method='highs-ipm')
    if result.status != 0:
        raise RuntimeError(f'Linear program not solved: {result.message}')
    return result
