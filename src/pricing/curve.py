"""Zero curve bootstrapped from deposit rates and par swap rates.

Single-curve setup: a swap's floating leg is valued off the same curve, and times are year
fractions without calendars or day counts. Discount factors D(t) are interpolated linearly
in log D, so forward rates are constant between pillars.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import brentq


@dataclass(frozen=True)
class ZeroCurve:
    times: NDArray[np.float64]
    log_discounts: NDArray[np.float64]

    def __post_init__(self) -> None:
        times = np.asarray(self.times, dtype=float)
        logs = np.asarray(self.log_discounts, dtype=float)
        if (times.ndim != 1 or len(times) < 2 or logs.shape != times.shape
                or not np.all(np.isfinite(times)) or not np.all(np.isfinite(logs))
                or times[0] != 0 or logs[0] != 0 or np.any(np.diff(times) <= 0)):
            raise ValueError('Curve pillars must be finite, strictly increasing, '
                             'and start at D(0)=1')
        times, logs = times.copy(), logs.copy()
        times.flags.writeable = logs.flags.writeable = False
        object.__setattr__(self, 'times', times)
        object.__setattr__(self, 'log_discounts', logs)

    def discount(self, t: ArrayLike) -> NDArray[np.float64]:
        """D(t) by log-linear interpolation between pillars, D(0) = 1."""
        t = np.asarray(t, dtype=float)
        if not np.all(np.isfinite(t)) or np.any(t < 0) or np.any(t > self.times[-1] + 1e-12):
            raise ValueError('Discount factors are defined from 0 to the last pillar')
        return np.exp(np.interp(t, self.times, self.log_discounts))

    def zero_rate(self, t: ArrayLike) -> NDArray[np.float64]:
        """Continuously compounded zero rate -ln D(t)/t, with its right limit at zero."""
        t = np.asarray(t, dtype=float)
        logs = np.log(self.discount(t))
        result = np.full_like(t, -self.log_discounts[1]/self.times[1])
        return np.divide(-logs, t, out=result, where=t != 0)


def payment_times(start: float, end: float, payments_per_year: int) -> NDArray[np.float64]:
    """T_i = start + i/payments_per_year for i = 1, ..., n, where T_n must equal the end."""
    if (not isinstance(payments_per_year, int) or payments_per_year <= 0
            or not math.isfinite(start) or not math.isfinite(end) or start < 0 or end <= start):
        raise ValueError('Use a positive integer frequency and finite 0 <= start < end')
    count = round((end - start)*payments_per_year)
    if count < 1 or not math.isclose(count, (end - start)*payments_per_year, abs_tol=1e-9):
        raise ValueError(f'{start} to {end} is not a whole number of payment periods')
    return start + np.arange(1, count + 1)/payments_per_year


def deposit_rate(curve: ZeroCurve, maturity: float) -> float:
    """Simple rate R with D(t) = 1/(1 + Rt)."""
    if not math.isfinite(maturity) or maturity <= 0:
        raise ValueError('Deposit maturity must be finite and positive')
    return float((1/curve.discount(maturity) - 1)/maturity)


def swap_rate(curve: ZeroCurve, start: float, end: float, payments_per_year: int) -> float:
    """S = (D(T0) - D(T_n))/sum_i delta D(T_i) with fixed payments T_i from T0 and
    delta = 1/payments_per_year.

    The floating leg from T0 to T_n is worth D(T0) - D(T_n), so a swap at rate S has value
    zero.
    """
    annuity = curve.discount(payment_times(start, end, payments_per_year)).sum()/payments_per_year
    return float((curve.discount(start) - curve.discount(end))/annuity)


def bootstrap(deposits: dict[float, float], swaps: dict[float, float],
              payments_per_year: int = 1) -> ZeroCurve:
    """Discount factors that reprice every deposit and par swap exactly.

    Instruments are processed together in maturity order. Deposits give their pillars
    directly; swaps fix a new pillar by a root search with log-linear interpolation.
    A deposit and swap at the same maturity must agree within 1e-12 in rate; otherwise
    the quotes are inconsistent with this sequential bootstrap and are rejected.
    """
    times, log_discounts = [0.], [0.]
    if not deposits and not swaps:
        raise ValueError('At least one deposit or swap quote is required')
    for maturity, rate in [*deposits.items(), *swaps.items()]:
        if not math.isfinite(maturity) or maturity <= 0 or not math.isfinite(rate):
            raise ValueError('Quotes require finite positive maturities and finite rates')

    def mispricing(log_discount: float, maturity: float, rate: float) -> float:
        trial = ZeroCurve(np.array([*times, maturity]), np.array([*log_discounts, log_discount]))
        return swap_rate(trial, 0., maturity, payments_per_year) - rate

    # Zero rates between -50% and 100% bracket the root
    for maturity in sorted(deposits.keys() | swaps.keys()):
        if maturity in deposits:
            if 1 + deposits[maturity]*maturity <= 0:
                raise ValueError('Deposit quotes must imply a positive discount factor')
            log_discount = -math.log1p(deposits[maturity]*maturity)
            if (maturity in swaps
                    and abs(mispricing(log_discount, maturity, swaps[maturity])) > 1e-12):
                raise ValueError(f'Inconsistent deposit and swap quotes at maturity {maturity}')
        else:
            log_discount = brentq(mispricing, -maturity, maturity/2,
                                  args=(maturity, swaps[maturity]), xtol=1e-15, rtol=1e-15)
        times.append(maturity)
        log_discounts.append(log_discount)
    return ZeroCurve(np.array(times), np.array(log_discounts))
