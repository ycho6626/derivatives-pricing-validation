# Derivative Pricing, Validated by Independent Methods

Does each pricing method agree with an independent one within a stated tolerance, and does its error shrink at the rate theory predicts?

This package prices European options by the Black-Scholes closed form, Monte Carlo simulation and a Crank-Nicolson finite-difference solver, and caps, floors and swaptions in a Hull-White model fitted to a zero curve bootstrapped from deposit and swap quotes. It also bounds the prices of an exchange option and a forward-start straddle without a model, by optimal transport over all joint laws consistent with vanilla option prices. Most of the thirty-one checks compare a method with an independent one, and the rest test properties such as robustness across parameter regimes, the coverage of confidence intervals, the settling of bounds and the convex order of price laws at two maturities, which rules out calendar arbitrage. All pass within their stated tolerances.

The [research note](docs/RESEARCH.md) explains the numerical choices and failure cases, the [extended experiments](docs/NUMERICAL_RESULTS.md) measure parameter sensitivity and off-grid hedge violations, and the [bibliography](docs/REFERENCES.md) identifies the established methods reproduced here.

## What I built

European options are priced three ways: by the Black-Scholes closed form as the reference, by Monte Carlo simulation with antithetic and control variates to reduce its variance, and by a Crank-Nicolson solver whose cell-averaged payoff and backward-Euler start-up steps keep second-order convergence despite the payoff's kink at the strike. The solver's grid spans the spot, the strike and the drift, with six standard deviations of margin. The closed form reproduces published examples in Hull and Haug. Numerical integration of the payoff gives an independent price and the variance of each Monte Carlo estimator, and Greeks of any pricer come from bump-and-revalue: central differences of its values under shifted inputs, with common random numbers for Monte Carlo.

For rates, a zero curve bootstrapped from deposit and par swap quotes in order of maturity gives the discount factor at any date, interpolated linearly in log so that forward rates stay constant between quoted maturities; quotes that share a maturity must agree. A Hull-White short-rate model fitted exactly to that curve prices caps and floors as options on zero-coupon bonds and swaptions by Jamshidian's decomposition, and exact simulation of the short rate and its time integral checks those closed forms. A series expansion keeps the variance of that integral accurate for short steps and weak mean reversion.

Vanilla options fix the risk-neutral law of each price at their maturity but not the joint law of two prices, so a payoff on two prices has only model-free bounds: its smallest and largest prices over couplings, the joint laws whose marginals are the given single-price laws. The bounds become linear programs (LPs) once each marginal is replaced by atoms, equally likely points at the conditional means of its quantile bins. HiGHS solves them over all couplings for an exchange option, and for a forward-start straddle over martingale couplings, under which the later price is expected to equal the earlier one in forward terms. The dual of the martingale LP is a superhedge, vanilla options and a forward position taken at the first date that together pay at least the straddle at every pair of atoms, though not necessarily between them.

## How each method is checked

Each row names what a check compares or tests, with its tolerance and the measured value, the worst case over the row's options or products.

| Method | Comparison | Measured | Tolerance |
|---|---|---:|---:|
| Closed form | Put-call parity $C - P = S e^{-qT} - K e^{-rT}$, absolute error | 1.1e-14 | ≤ 1e-12 |
| Closed form | Numerical integration of the payoff against the lognormal density, absolute error | 1.4e-14 | ≤ 1e-10 |
| Closed form | Analytic Greeks against bump-and-revalue of the closed form with bumps of 1e-5 to 1e-4, scaled error | 4.9e-8 | ≤ 1e-6 |
| Monte Carlo | Prices against the closed form, three estimators, $2^{20}$ paths, largest absolute error in standard errors | 1.92 | ≤ 4 |
| Monte Carlo | Standard errors against population reference values by numerical integration, largest relative error | 3.4e-3 | ≤ 0.01 |
| Monte Carlo | Slope of log RMSE on log paths, $2^{10}$ to $2^{16}$ paths, 400 runs each | -0.489 | -0.5 ± 0.05 |
| Monte Carlo | Coverage of 95% confidence intervals in the same runs | 0.937 | 0.95 ± 0.02 |
| Monte Carlo | Bump-and-revalue Greeks with common random numbers against analytic Greeks, $64 \times 2^{15}$ paths, largest absolute error in standard errors | 1.86 | ≤ 4 |
| Crank-Nicolson | Prices against the closed form, $1600 \times 1600$ grid, absolute error | 2.6e-5 | ≤ 1e-4 |
| Crank-Nicolson | Slope of log error on log grid size, 100 to 1600 steps | -2.01 | -2 ± 0.05 |
| Crank-Nicolson | Domain padding 6 against at least 10 standard deviations at equal spacing, absolute difference | 7.4e-13 | ≤ 1e-8 |
| Crank-Nicolson | Bump-and-revalue Greeks against analytic Greeks, $800 \times 800$ grid, scaled error | 1.7e-4 | ≤ 1e-3 |
| Zero curve | Repricing of the deposit and swap quotes, absolute rate error | 3.0e-16 | ≤ 1e-12 |
| Zero curve | Recovery of Nelson-Siegel discount factors at quoted pillars, absolute discount-factor error | 1.1e-16 | ≤ 1e-12 |
| Hull-White | Simulated discount factors and forward bond prices against the curve, largest absolute error in standard errors | 1.76 | ≤ 4 |
| Hull-White | Caps and floors, closed form against simulation, largest absolute error in standard errors | 2.62 | ≤ 4 |
| Hull-White | Swaptions, Jamshidian decomposition against simulation, largest absolute error in standard errors | 2.03 | ≤ 4 |
| Hull-White | Cap - floor and payer - receiver against the swap values, absolute error | 8.8e-16 | ≤ 1e-12 |
| Optimal transport | Exchange option: LP bounds over all couplings against the comonotone and countermonotone couplings of the same 200 atoms, absolute error | 3.6e-15 | ≤ 1e-9 |
| Optimal transport | Exchange option: quantile-function couplings of the lognormal marginals against Margrabe at correlation +1 and -1, absolute error | 1.8e-14 | ≤ 1e-10 |
| Optimal transport | Exchange option: LP lower bound against Margrabe at correlation +1, 200 atoms, absolute error | 1.8e-6 | ≤ 1.6e-4 |
| Optimal transport | Exchange option: LP upper bound against Margrabe at correlation -1, 200 atoms, absolute error | 2.3e-4 | ≤ 7.5e-4 |
| Martingale transport | Forward-start straddle: discretized marginals at $T_1$ and $T_2$ in convex order, largest violation over the 400 atoms | 0 | ≤ 1e-12 |
| Martingale transport | Forward-start straddle: primal against dual LP, lower and upper bound, absolute difference | 8.9e-15 | ≤ 1e-9 |
| Martingale transport | Forward-start straddle: dual portfolios against the payoff on all $200^2$ grid pairs, largest shortfall | 1.6e-13 | ≤ 1e-9 |
| Martingale transport | Forward-start straddle: Black-Scholes price within the bounds, position from lower (0) to upper (1) | 0.683 | 0.5 ± 0.5 |
| Martingale transport | Forward-start straddle: change of the bounds from 100 to 200 atoms over the change from 50 to 100, largest ratio | 0.403 | ≤ 0.5 |
| Robustness | PDE stress grid: 162 options, 3200 steps, largest absolute error / spot | 9.9e-6 | ≤ 2.0e-5 |
| Robustness | Hull-White integrated variance: 30 regimes against quadrature, relative error | 4.7e-15 | ≤ 1e-11 |
| Robustness | Interleaved deposit/swap maturities, absolute repricing error | 1e-17 | ≤ 1e-12 |
| Robustness | Martingale primal constraints and complementary slackness, largest residual | 1.7e-16 | ≤ 1e-9 |

The six European options are calls and puts on a spot $S = 100$ with strikes $K$ = 80, 100 and 120, maturity $T = 1$ year, rate $r = 0.05$, dividend yield $q = 0.02$ and volatility $\sigma = 0.2$, where a scaled error divides a Greek's error by its largest analytic value over the six options. The exchange option's second asset has spot 100, $q = 0.01$ and $\sigma = 0.3$, and the forward-start straddle sets its strike at $T_1 = 0.5$ and pays at $T_2 = 1$. The robustness rows cover 162 options across rates, volatilities, maturities and moneyness, listed in the [extended experiments](docs/NUMERICAL_RESULTS.md#pde-parameter-study).

Identities allow 1e-12, a margin over rounding. Statistical checks allow about four standard deviations of their own sampling error, so with correct methods all 66 comparisons in standard errors pass together with probability at least 99.2%. Numerical checks allow a margin above each method's expected accuracy, and the docstrings in `validation.py` derive each tolerance.

## Convergence

![Monte Carlo RMSE against the number of paths for the three estimators, and the largest Crank-Nicolson error against the grid size, on logarithmic axes with reference slopes of -1/2 and -2](figures/convergence.png)

Monte Carlo errors fall as the inverse square root of the number of paths for all three estimators, which change only the constant: by numerical integration, antithetic sampling reduces the variance per payoff evaluation 1.1 to 18 times and the control variate 1.3 to 50 times, depending on the strike. Crank-Nicolson errors fall fourfold with each doubling of the grid.

| Paths | RMSE, plain | RMSE, antithetic | RMSE, control variate |
|---:|---:|---:|---:|
| 1,024 | 0.4460 | 0.3256 | 0.1816 |
| 4,096 | 0.2213 | 0.1568 | 0.0842 |
| 16,384 | 0.1092 | 0.0831 | 0.0438 |
| 65,536 | 0.0589 | 0.0420 | 0.0232 |
| 95% coverage | 0.937 | 0.945 | 0.951 |

| Grid | Largest absolute error | Ratio to the next grid |
|---:|---:|---:|
| $100 \times 100$ | 6.8e-3 | 4.06 |
| $200 \times 200$ | 1.7e-3 | 4.00 |
| $400 \times 400$ | 4.2e-4 | 3.99 |
| $800 \times 800$ | 1.1e-4 | 3.99 |
| $1600 \times 1600$ | 2.6e-5 |  |

## Model-free bounds by optimal transport

The atoms keep each marginal's mean. With the same $n$ bins for both marginals they also keep the convex order that martingale couplings require, because the top $k$ atoms sum to $n$ times the integral of the quantile function above $1 - k/n$.

The exchange option pays $(S_1 - S_2)^+$, a submodular function of the two prices, so the countermonotone coupling attains the upper bound and the comonotone coupling the lower bound (Cambanis, Simons and Stout 1976). With lognormal marginals these couplings are Black-Scholes models with correlation $-1$ and $+1$, priced by Margrabe's formula. The linear programs differ from those prices only through the one bin where $S_1 - S_2$ changes sign, because the payoff is linear on either side of $S_1 = S_2$.

For the forward-start straddle $\lvert S(T_2) - S(T_1) \rvert$, the bounds widen slightly as the grid refines and settle on either side of the Black-Scholes price:

| Atoms per marginal | Lower bound | Upper bound |
|---:|---:|---:|
| 50 | 5.2338 | 13.7293 |
| 100 | 5.1298 | 13.7657 |
| 200 | 5.0994 | 13.7803 |
| Black-Scholes price | 11.0304 | |

The dual linear program turns each bound into a portfolio (Beiglböck, Henry-Labordère and Penkner 2013): options expiring at $T_1$ and $T_2$ with cash, held from time 0, and forward contracts from $T_1$ to $T_2$ in a quantity set by $S(T_1)$. On every grid pair the superhedge pays at least the straddle and the subhedge at most, and each costs its bound. Cash and forward positions can move between the legs without changing the payoff; the report fixes them so that the $T_1$ leg holds no cash and the $T_2$ leg no forward.

| Dual portfolio per straddle | Superhedge (upper bound) | Subhedge (lower bound) |
|---|---:|---:|
| Cash, present value | 6.51 | 0.14 |
| Options expiring at $T_1$, present value | -6.80 | -7.94 |
| Options expiring at $T_2$, present value | 14.07 | 12.90 |
| Forward contracts expiring at $T_1$ | 0.06 | -0.64 |
| Forwards from $T_1$ to $T_2$ held when $S(T_1)$ = 80, 100, 120 | 1.87, 0.25, -1.06 | 0.53, 0.09, -0.12 |
| Total, present value | 13.7803 | 5.0994 |

![Static option payoffs of the superhedge and the subhedge at T1 and T2, and both portfolios against the straddle payoff for S(T1) near 100](figures/martingale_hedge.png)

The superhedge is long options at every $T_2$ strike and short options at almost every $T_1$ strike. By complementary slackness, the optimal martingale coupling sends each $S(T_1)$ only to values of $S(T_2)$ where the superhedge touches the payoff. These form two groups of adjacent atoms for every $S(T_1)$, with two destinations in all for 45 of the 200 states, three for 112 and four for 43; for $S(T_1) = 100.1$ they are 87.3 and 114.0.

At 400 atoms the bounds are [5.0845, 13.7864], so the 200-atom values are not accurate to four decimals for the continuous marginals. Between grid points the interpolated portfolios can fail: at sampled points the 200-atom superhedge falls short of the straddle by up to 0.74 and the subhedge exceeds it by up to 0.89 per straddle. The [discretization and off-grid results](docs/NUMERICAL_RESULTS.md#transport-discretization-and-hedge-extension) give the sampling rule, the larger failures in the tails and the sensitivity experiments.

## Run it

With Python 3.12 and [uv](https://docs.astral.sh/uv/), from a clone of this repository:

```sh
uv sync --locked
uv run python -m pricing    # every check and the tables above, in about a minute
uv run pytest
uv run ruff check
uv run python scripts/numerical_study.py   # extended parameter and hedge diagnostics
uv run python scripts/refresh_readme.py    # refresh tables only when all checks pass
uv run --group figures python scripts/convergence_figure.py
uv run --group figures python scripts/hedge_figure.py
```

```python
from pricing import black_scholes, finite_difference, monte_carlo
from pricing.black_scholes import EuropeanOption, Market

market = Market(spot=100., rate=.05, dividend_yield=.02, volatility=.2)
call = EuropeanOption('call', strike=100., maturity=1.)
black_scholes.price(call, market)                                       # 9.227006
finite_difference.price(call, market, space_steps=800, time_steps=800)  # 9.227033
monte_carlo.price(call, market, paths=2**20, seed=7, estimator='control variate')
# Estimate(value=9.223917..., standard_error=0.005547...)
```

| Module in `src/pricing/` | Content |
|---|---|
| `black_scholes.py` | Closed-form prices and analytic Greeks |
| `monte_carlo.py` | Plain, antithetic and control-variate estimators |
| `finite_difference.py` | Crank-Nicolson solver with Rannacher start-up |
| `quadrature.py` | Prices and estimator variances by numerical integration |
| `greeks.py` | Bump-and-revalue Greeks for any pricer |
| `curve.py` | Zero-curve bootstrap, swap and deposit rates |
| `hull_white.py` | Closed forms and exact simulation for caps, floors and swaptions |
| `transport.py` | Quantile atoms, coupling and martingale linear programs, dual portfolios |
| `validation.py` | The thirty-one checks, printed by `python -m pricing` |
| `studies.py` | Parameter experiments, primal support and off-grid hedge diagnostics |

## Scope

Volatility and rates are constant for the European options, and exercise is European only. The curve uses one set of discount factors for discounting and forward rates, year fractions instead of calendars and day counts, and illustrative quotes rather than market data. The Hull-White parameters are fixed, not calibrated to cap or swaption prices. The transport bounds and the dual portfolios hold for the discretized marginals only. Prices accept zero maturity and zero volatility, while Greeks require both to be positive, with bumps that stay inside the valid inputs, and Jamshidian swaptions require nonnegative strikes. The [input-contract table](docs/RESEARCH.md#curve-instruments-and-limiting-contracts) lists the supported limits and restrictions.
