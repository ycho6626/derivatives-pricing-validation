# Numerical agreement, discretization and hedge validity

Agreement between pricing methods is useful only when the methods' errors are understood.
This project studies three distinct questions: whether a numerical price matches a known
answer, whether refinement removes its error, and whether a discrete optimization result
supports the financial claim made about it. The [generated experiments](NUMERICAL_RESULTS.md)
separate those questions. They use synthetic inputs and make no claim about trading returns.

The principal findings are:

- A PDE price can stabilize under mesh refinement while its domain remains too narrow.
  Including drift and strike location fixes the demonstrated failure; spatial, temporal
  and domain refinement must still be checked separately.
- An exact transition law can be implemented inaccurately. Rewriting the Hull-White
  integrated variance removes cancellation at small mean reversion or short time intervals.
- A discrete martingale LP can have a negligible duality gap while its interpolated hedge
  fails away from the grid. Solver accuracy, approximation of the marginals, and hedge
  validity are different error measures.

## Methods reproduced and implementation choices

The pricing formulas, variance-reduction methods, Rannacher start-up, Jamshidian
decomposition, and martingale-transport duality are established methods from the
[references](REFERENCES.md). This is an implementation and validation study, not a claim to
have invented those methods or a new pricing model.

Repository-specific work consists of combining independent comparisons, making the
discretization and normalization choices explicit, constructing reproducible failure
cases, and measuring the limitations of the resulting prices and hedge portfolios.
HiGHS performs the LP optimization; SciPy supplies quadrature, root finding, normal
distribution functions and tridiagonal linear algebra. The repository implements the
pricing equations, simulation, constraints, payoff smoothing and diagnostics around them.

The European Monte Carlo pricer samples terminal prices exactly and therefore has no
time-discretization bias. Antithetic pairs count as one independent observation and two
payoff evaluations. The control coefficient is fitted on the pricing sample, creating
finite-sample bias of order 1/N. The quadrature variance reference uses the population
optimal coefficient, so it is an asymptotic reference for that fitted estimator. Confidence
interval checks are statistical diagnostics, not a proof that every interval or parameter
regime has nominal coverage. Common random numbers reduce noise in bumped Greeks.

## PDE: mesh convergence is conditional on domain choice

The solver uses a symmetric log-price grid so the initial spot is exactly a node. Its
half-width is

$$
H=|\log(K/S)|+|r-q-\sigma^2/2|T+w\sigma\sqrt{T}.
$$

The first two terms accommodate strike location and log-price drift. The last term is
tail padding, with default w=6. The payoff is cell-averaged and the first two time steps
are replaced by four backward-Euler half steps before Crank-Nicolson. This follows the
smoothing/start-up approach of Pooley-Vetzal-Forsyth and Giles-Carter.

For S=100, K=100 exp(0.1), r=10%, q=0, sigma=1%, T=1, the former spot-only domain gave
0.307771 at 400 steps and 0.307748 at 1600 steps. The analytic value is 0.398940618.
Refinement could not remove the boundary error. The corrected regression is covered by
`tests/test_stability.py`; the study varies space steps, time steps and domain padding
independently. Domain comparisons preserve dx and dt by adding whole spatial cells.

The broader Cartesian experiment covers 162 contracts specified in the generated report.
The worst price error is 0.01590527 at 800 steps, 0.00397677 at 1600, and 0.00099414 at
3200, at spot 100. The 800-step grid does **not** meet the chosen 0.002 price-error budget
across that entire set. The validation gate therefore uses 3200 steps without relaxing
the budget. This remains a finite parameter study, not a uniform error bound for every
accepted input. Extreme drift-to-diffusion ratios and very wide log domains can require
further refinement or a different discretization.

## Hull-White: stable evaluation of an exact law

For tau=T-t and x=a tau, the variance of the integrated Ornstein-Uhlenbeck noise is

$$
V(t,T)=\sigma^2\tau^3 f(x),\qquad
f(x)=\frac{x+2\operatorname{expm1}(-x)-\tfrac12\operatorname{expm1}(-2x)}{x^3}.
$$

For x<0.1 the implementation evaluates the series

$$
f(x)=\frac13-\frac{x}{4}+\frac{7x^2}{60}-\frac{x^3}{24}+\cdots,
\qquad
[x^{n-3}]f(x)=\frac{(-1)^n(2-2^{n-1})}{n!}.
$$

Terms through n=16 are used. This includes the Ho-Lee limit a=0 and avoids subtracting
large, nearly equal exponentials. Bond convexity is expressed through state variance and
covariance instead of differences of integrated variances. No negative variance is clipped.

Tests compare 30 combinations of mean reversion and time interval with an 80-digit
Decimal evaluation of the original identity. A separate validation check integrates the
squared OU noise kernel numerically. Simulation tests check the sampled integral variance
and mean at daily intervals, including a=0 and a=0.001. The former a=0.001, sigma=0.01,
tau=1/365 failure returned zero instead of approximately 6.85487e-13.

These comparisons are independent numerical evaluations, but the Hull-White analytical
and simulation pricers still share model primitives, including bond valuation. They are
not independently authored implementations. The curve and martingale expectation checks
provide additional constraints on those shared primitives.

## Curve instruments and limiting contracts

The bootstrap processes the union of deposit and swap maturities in increasing order.
At a shared maturity, the deposit determines the discount factor and the swap must
reprice within 1e-12 in rate. Conflicting quotes raise an error. This is exact fitting
under the specified single-curve interpolation, not a least-squares fit to noisy markets.
Recovery of a Nelson-Siegel curve is tested at quoted pillars; log-linear interpolation
does not recover the continuous Nelson-Siegel curve between them.

| API | Supported boundary or restriction |
|---|---|
| European prices: closed form, MC, PDE, quadrature | Positive spot and strike; nonnegative maturity and volatility. Zero maturity/volatility uses deterministic discounted intrinsic value. |
| Analytic Greeks | Strictly positive maturity and volatility; no derivative is assigned at a deterministic payoff kink. |
| Central bumped Greeks | Every bump is positive and stays inside the positive spot, volatility and maturity domain. |
| Monte Carlo | At least two paths; antithetic sampling requires an even count of at least four. Deterministic payoffs return zero standard error. |
| Exchange option | Common discount rate, correlation in [-1,1]; equal volatilities at correlation 1 and zero maturity are supported. |
| Hull-White | Nonnegative a and sigma; zero sigma and initial-time fixings are supported. |
| Jamshidian swaptions | Nonnegative fixed strike, ensuring nonnegative coupon weights for the monotone decomposition. Negative-strike swaptions are explicitly outside this API. |
| Curve | Finite, strictly increasing pillars starting at D(0)=1; no extrapolation beyond the last pillar. Negative rates are allowed. The swap root bracket covers zero rates from -50% to 100%. |
| Martingale dual portfolios | Strictly increasing, equally weighted atom vectors normalized to mean one. Deterministic atoms can be used for primal bounds, but not this dual normalization. |

## Transport: what the bounds and hedges establish

The continuous theoretical problem prescribes entire marginal laws, equivalently a
continuum of arbitrage-free vanilla prices. This repository starts with synthetic
lognormal marginals and replaces each quantile bin by its conditional mean. It does not
infer a smile from a finite set of observed market quotes.

The atomization preserves means and the convex order needed for martingale feasibility.
It changes vanilla prices. In the base case, the largest vanilla approximation error at
the atom strikes falls from about 0.0821 at 50 atoms to 0.00965 at 400 atoms. The generated
report measures this directly under each marginal.

The finite LP lower/upper values move from [5.099421, 13.780348] at 200 atoms to
[5.084535, 13.786384] at 400. A duality gap around rounding error certifies agreement for
that finite problem. Successive changes estimate sensitivity to this discretization;
they do not establish an error bar or certified enclosure for the continuous problem.
The Black-Scholes continuous model is not a feasible coupling of the atomized marginals,
so its price lying inside their finite bounds is a sanity check, not a proof of correctness.

Complementary slackness puts mass only at contacts between the payoff and the optimal
dual portfolio. It does not force exactly two destinations from each state. At 200 atoms,
the returned upper optimizer has 45 states with two destinations, 112 with three, and 43
with four, using joint probability >1e-10 to define positive support. The illustrated
state near 100 has two. A different optimizer or solver can resolve degeneracy differently.

The off-grid experiment specifies one extension: linear static payoffs with linear tails,
and linearly interpolated dynamic positions with constant tails. At 200 atoms its sampled
interior superhedge shortfall reaches 0.739667 and its subhedge excess 0.889337, despite
grid violations below 2e-13. Extending the sampled range exposes much larger failures.
These portfolios are therefore **grid hedges only**. Neither their interpolated payoffs
nor their discrete expectation costs are certified executable continuous-market hedges.
Prices for the static option positions would also change under continuous marginals.

The sensitivity table varies volatility and the strike-setting date with all other inputs
fixed. It gives an economic interpretation to the width of the admissible interval,
while retaining the discretization caveat. A next mathematical extension would impose
off-grid/tail inequalities or derive a certified approximation bound. That extension is
not claimed here.

## Reproduction and interpretation

From the project root, use `uv sync --locked`, `uv run pytest`, and `uv run python -m pricing`.
Run `uv run python scripts/numerical_study.py` for the experiments and
`uv run python scripts/refresh_readme.py` to refresh the main result tables after all
validation checks pass. Figure commands are in the README. Dependency versions are
pinned in `uv.lock`; random streams use explicit seeds. LP residuals and a nonunique
optimizer's support may differ at rounding scale across platforms.

The evidence supports numerical pricing and model-validation skills: deriving
independent checks, isolating errors, interpreting optimization duals, and reporting
negative results. It does not establish market calibration quality, empirical alpha,
transaction-cost robustness or production trading readiness.
