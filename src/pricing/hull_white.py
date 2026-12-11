"""Hull-White short-rate model fitted to a zero curve: caps, floors and swaptions.

dr = (theta(t) - a r) dt + sigma dW. Writing r = x + phi with dx = -a x dt + sigma dW and
x(0) = 0, the deterministic shift phi absorbs theta and is fixed by the zero curve, so the
model reproduces every discount factor P(0, T) of the curve (Brigo and Mercurio 2006,
section 3.3). Options
on zero-coupon bonds have a closed form; a caplet is a put on a bond, and a swaption
decomposes into bond options at the short rate where the underlying swap is at par
(Jamshidian 1989). The independent check samples x and its time integral exactly.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import brentq
from scipy.special import ndtr

from pricing.curve import ZeroCurve, payment_times
from pricing.monte_carlo import Estimate


@dataclass(frozen=True)
class HullWhite:
    curve: ZeroCurve
    mean_reversion: float
    volatility: float

    def __post_init__(self) -> None:
        if (not math.isfinite(self.mean_reversion) or self.mean_reversion < 0
                or not math.isfinite(self.volatility) or self.volatility < 0):
            raise ValueError('Mean reversion and volatility must be finite and nonnegative')

    def loading(self, t: float, maturity: float) -> float:
        """B(t, T) = (1 - exp(-a (T - t)))/a, the bond's log-price sensitivity to x(t)."""
        if not (math.isfinite(t) and math.isfinite(maturity) and 0 <= t <= maturity):
            raise ValueError('Bond dates must satisfy finite 0 <= t <= maturity')
        return _decay_integral(self.mean_reversion, maturity - t)

    def state_variance(self, t: float) -> float:
        """Var[x(t)] = sigma^2 (1 - exp(-2at))/(2a), including the a=0 limit."""
        return self.volatility**2*_decay_integral(2*self.mean_reversion, t)

    def integrated_variance(self, t: float, maturity: float) -> float:
        """V(t, T) = Var[int_t^T x(u) du | x(t)]
        = sigma^2 tau^3 f(a tau), with f(x) = (x + 2 expm1(-x) - expm1(-2x)/2)/x^3.

        For small x, evaluate its Taylor series; f(0)=1/3. Subtracting exponentials directly
        loses the entire variance for short steps or small mean reversion.
        """
        if not (math.isfinite(t) and math.isfinite(maturity) and 0 <= t <= maturity):
            raise ValueError('Variance dates must satisfy finite 0 <= t <= maturity')
        a, tau = self.mean_reversion, maturity - t
        x = a*tau
        if x < .1:
            # Coefficient of x^(n-3): (-1)^n (2 - 2^(n-1))/n!, n >= 3.
            factor = 0.
            for n in range(16, 2, -1):
                factor = factor*x + (-1)**n*(2 - 2**(n - 1))/math.factorial(n)
        else:
            factor = (x + 2*math.expm1(-x) - math.expm1(-2*x)/2)/x**3
        return self.volatility**2*tau**3*factor

    def bond(self, t: float, maturity: float,
             x: NDArray[np.float64] | float) -> NDArray[np.float64] | float:
        """P(t, T) = P(0, T)/P(0, t) exp((V(t, T) - V(0, T) + V(0, t))/2 - B(t, T) x(t))."""
        ratio = self.curve.discount(maturity)/self.curve.discount(t)
        loading = self.loading(t, maturity)
        covariance = self.volatility**2*self.loading(0, t)**2/2
        convexity = -loading**2*self.state_variance(t)/2 - loading*covariance
        return ratio*np.exp(convexity - loading*x)

    def bond_option(self, kind: str, expiry: float, maturity: float, strike: float) -> float:
        """Call or put at time 0 on the bond P(T, S), exercised at T for the strike X:

            omega (P(0, S) N(omega h) - X P(0, T) N(omega (h - sigma_p))),
            h = ln(P(0, S) / (X P(0, T))) / sigma_p + sigma_p / 2,
            sigma_p = sigma sqrt((1 - exp(-2aT)) / (2a)) B(T, S).
        """
        if kind not in ('call', 'put') or not math.isfinite(strike) or strike <= 0:
            raise ValueError('Bond options require call/put kind and finite positive strike')
        omega = {'call': 1, 'put': -1}[kind]
        loading = self.loading(expiry, maturity)
        total_volatility = math.sqrt(self.state_variance(expiry))*loading
        bond_to_maturity, bond_to_expiry = self.curve.discount([maturity, expiry])
        if total_volatility == 0:
            return float(max(omega*(bond_to_maturity - strike*bond_to_expiry), 0.))
        h = (math.log(bond_to_maturity/(strike*bond_to_expiry))/total_volatility
             + total_volatility/2)
        return float(omega*(bond_to_maturity*ndtr(omega*h)
                            - strike*bond_to_expiry*ndtr(omega*(h - total_volatility))))


@dataclass(frozen=True)
class Cap:
    """Caplets or floorlets on the simple rate L_i over [T_{i-1}, T_i], paid at T_i.

    T_i = start + i delta with delta = 1/payments_per_year up to the end; the first rate is
    set at the start, which may be time 0. A caplet pays delta (L_i - K)^+ and a
    floorlet delta (K - L_i)^+.
    """

    kind: str
    strike: float
    start: float
    end: float
    payments_per_year: int

    def __post_init__(self) -> None:
        payment_times(self.start, self.end, self.payments_per_year)
        if (self.kind not in ('cap', 'floor') or not math.isfinite(self.strike)
                or 1 + self.strike/self.payments_per_year <= 0):
            raise ValueError('Use cap/floor kind and a finite strike with 1 + K delta > 0')


@dataclass(frozen=True)
class Swaption:
    """European option at the expiry T0 to enter a swap to T_n = T0 + tenor.

    A payer swaption pays the fixed rate K and a receiver swaption receives it, with fixed
    payments every 1/payments_per_year years and the floating leg worth 1 - P(T0, T_n).
    """

    kind: str
    strike: float
    expiry: float
    tenor: float
    payments_per_year: int

    def __post_init__(self) -> None:
        payment_times(self.expiry, self.expiry + self.tenor, self.payments_per_year)
        if (self.kind not in ('payer', 'receiver')
                or not math.isfinite(self.strike) or self.strike < 0):
            raise ValueError('Jamshidian swaptions require payer/receiver kind '
                             'and nonnegative strike')


def price(model: HullWhite, product: Cap | Swaption) -> float:
    """Closed form: caplets as bond puts, swaptions by Jamshidian's decomposition."""
    match product:
        case Cap(kind=kind, strike=strike, payments_per_year=frequency):
            # delta (L - K)^+ paid at T_i is worth, at T_{i-1},
            # (1 + K delta)(1/(1 + K delta) - P(T_{i-1}, T_i))^+
            payments = payment_times(product.start, product.end, frequency)
            bond_notional = 1 + strike/frequency
            option = {'cap': 'put', 'floor': 'call'}[kind]
            return bond_notional*sum(model.bond_option(option, payment - 1/frequency, payment,
                                                       1/bond_notional) for payment in payments)
        case Swaption(kind=kind, strike=strike, expiry=expiry, payments_per_year=frequency):
            payments = payment_times(expiry, expiry + product.tenor, frequency)
            coupons = np.full(len(payments), strike/frequency)
            coupons[-1] += 1

            # The coupon bond decreases in x(T0); its payer swap value increases.
            def coupon_bond(x: float) -> float:
                return float(coupons@np.array([model.bond(expiry, t, x) for t in payments]))

            critical = brentq(lambda x: coupon_bond(x) - 1, -1, 1, xtol=1e-14)
            option = {'payer': 'put', 'receiver': 'call'}[kind]
            return float(sum(coupon*model.bond_option(option, expiry, payment,
                                                      float(model.bond(expiry, payment, critical)))
                             for coupon, payment in zip(coupons, payments, strict=True)))
    raise TypeError(f'Unsupported product {product!r}')


def simulate(model: HullWhite, times: NDArray[np.float64], paths: int,
             seed: int | np.random.SeedSequence) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Exact samples of x(t) and the discount factor D(0, t) = exp(-int_0^t r du) at times
    0 <= t1 < t2 < ...

    Between consecutive times s < t, x(t) and int_s^t x du are jointly normal given x(s):
    means x(s) exp(-a Delta) and x(s) B(s, t), variances sigma^2 (1 - exp(-2a Delta))/(2a)
    and V(s, t), covariance sigma^2 B(s, t)^2/2, with Delta = t - s. Then
    D(0, t) = P(0, t) exp(-V(0, t)/2 - int_0^t x du).
    """
    times = np.asarray(times, dtype=float)
    if (times.ndim != 1 or not np.all(np.isfinite(times)) or np.any(times < 0)
            or np.any(np.diff(times) <= 0) or not isinstance(paths, int) or paths < 2):
        raise ValueError('Use increasing nonnegative finite times and integer paths >= 2')
    initial_discounts = model.curve.discount(times)
    a, sigma = model.mean_reversion, model.volatility
    if sigma == 0:
        return np.zeros((len(times), paths)), np.repeat(initial_discounts[:, None], paths, axis=1)
    rng = np.random.default_rng(seed)
    x, integral = np.zeros(paths), np.zeros(paths)
    states, discounts = np.empty((len(times), paths)), np.empty((len(times), paths))
    previous = 0.
    for k, t in enumerate(times):
        if t == 0:
            states[k], discounts[k] = 0., 1.
            continue
        loading = model.loading(previous, t)
        state_variance = model.state_variance(t - previous)
        covariance = sigma**2*loading**2/2
        conditional_variance = (model.integrated_variance(previous, t)
                                - covariance**2/state_variance)
        first_draw, second_draw = rng.standard_normal((2, paths))
        integral += x*loading + (covariance/math.sqrt(state_variance)*first_draw
                                 + math.sqrt(conditional_variance)*second_draw)
        x = x*math.exp(-a*(t - previous)) + math.sqrt(state_variance)*first_draw
        states[k] = x
        discounts[k] = (model.curve.discount(t)
                        * np.exp(-model.integrated_variance(0, t)/2 - integral))
        previous = t
    return states, discounts


def monte_carlo(model: HullWhite, product: Cap | Swaption, paths: int,
                seed: int | np.random.SeedSequence) -> Estimate:
    """Mean discounted payoff over exact paths, each option valued at its fixing or expiry."""
    match product:
        case Cap(kind=kind, strike=strike, payments_per_year=frequency):
            payments = payment_times(product.start, product.end, frequency)
            fixings = payments - 1/frequency
            states, discounts = simulate(model, fixings, paths, seed)
            omega = {'cap': 1, 'floor': -1}[kind]
            samples = sum(discount*np.maximum(omega*(1 - (1 + strike/frequency)
                                                     * model.bond(fixing, payment, state)), 0)
                          for fixing, payment, state, discount
                          in zip(fixings, payments, states, discounts, strict=True))
        case Swaption(kind=kind, strike=strike, expiry=expiry, payments_per_year=frequency):
            payments = payment_times(expiry, expiry + product.tenor, frequency)
            states, discounts = simulate(model, np.array([expiry]), paths, seed)
            coupon_bond = (strike/frequency*sum(model.bond(expiry, t, states[0]) for t in payments)
                           + model.bond(expiry, payments[-1], states[0]))
            omega = {'payer': 1, 'receiver': -1}[kind]
            samples = discounts[0]*np.maximum(omega*(1 - coupon_bond), 0)
        case _:
            raise TypeError(f'Unsupported product {product!r}')
    return Estimate(float(samples.mean()), float(samples.std(ddof=1)/math.sqrt(paths)))


def _decay_integral(a: float, tau: float) -> float:
    """Integral of exp(-a u) over [0, tau], continuous at a=0."""
    if not math.isfinite(tau) or tau < 0:
        raise ValueError('Time interval must be finite and nonnegative')
    return tau if a == 0 else -math.expm1(-a*tau)/a
