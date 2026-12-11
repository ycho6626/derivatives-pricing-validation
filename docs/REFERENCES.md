# References and their role

These sources describe the established methods reproduced by this project. The
implementation choices, tests and measured limitations are described in
[RESEARCH.md](RESEARCH.md). Links identify sources; no textbook page number is inferred
from a numerical example alone.

- Black, F., and Scholes, M. (1973). “The Pricing of Options and Corporate Liabilities.”
  *Journal of Political Economy*, 81(3), 637-654.
  [DOI](https://doi.org/10.1086/260062). Closed-form European pricing and the pricing PDE.
- Hull, J. C. (2022). *Options, Futures, and Other Derivatives*, 11th edition. Pearson.
  ISBN 978-0-13-693997-9. [Publisher preview](https://api.pageplace.de/preview/DT0400.9781292410623_A42194213/preview-9781292410623_A42194213.pdf).
  Standard derivatives reference; the regression fixture specifies S=42, K=40,
  r=10%, sigma=20%, T=0.5 and rounded call/put values 4.76/0.81 explicitly.
- Haug, E. G. (2007). *The Complete Guide to Option Pricing Formulas*, 2nd edition.
  McGraw-Hill. ISBN 978-0-07-138997-6.
  [Bibliographic record](https://openlibrary.org/books/OL7299213M).
  Dividend-paying index and currency-option benchmark examples.
- Glasserman, P. (2004). *Monte Carlo Methods in Financial Engineering*. Springer.
  [DOI](https://doi.org/10.1007/978-0-387-21617-1).
  Antithetic/control variates, error estimation and simulation methodology.
- Pooley, D. M., Vetzal, K. R., and Forsyth, P. A. (2003). “Convergence remedies for
  non-smooth payoffs in option pricing.” *Journal of Computational Finance*, 6(4), 25-40.
  [DOI](https://doi.org/10.21314/JCF.2003.101);
  [author manuscript, dated 2002](https://cs.uwaterloo.ca/~paforsyt/report.pdf).
  Payoff averaging combined with modified time stepping.
- Rannacher, R. (1984). “Finite element solution of diffusion problems with irregular
  data.” *Numerische Mathematik*, 43, 309-327.
  [DOI](https://doi.org/10.1007/BF01390130). Start-up smoothing for nonsmooth data.
- Giles, M. B., and Carter, R. (2006). “Convergence analysis of Crank-Nicolson and
  Rannacher time-marching.” *Journal of Computational Finance*, 9(4), 89-112.
  [DOI](https://doi.org/10.21314/JCF.2006.152);
  [author copy](https://people.maths.ox.ac.uk/~gilesm/files/giles_carter.pdf).
  Convergence and the choice of four backward-Euler half steps.
- Brigo, D., and Mercurio, F. (2006). *Interest Rate Models — Theory and Practice:
  With Smile, Inflation and Credit*, 2nd edition. Springer, section 3.3.
  [DOI](https://doi.org/10.1007/978-3-540-34604-3). Hull-White model representation.
- Jamshidian, F. (1989). “An Exact Bond Option Formula.” *Journal of Finance*, 44(1),
  205-209. [DOI](https://doi.org/10.1111/j.1540-6261.1989.tb02413.x).
  Coupon-bond option decomposition used for swaptions.
- Margrabe, W. (1978). “The Value of an Option to Exchange One Asset for Another.”
  *Journal of Finance*, 33(1), 177-186.
  [DOI](https://doi.org/10.1111/j.1540-6261.1978.tb03397.x).
  Exchange-option closed form and extremal-correlation benchmarks.
- Breeden, D. T., and Litzenberger, R. H. (1978). “Prices of State-Contingent Claims
  Implicit in Option Prices.” *Journal of Business*, 51(4), 621-651.
  [DOI](https://doi.org/10.1086/296025). Marginal distributions implied by a continuum
  of vanilla option prices.
- Cambanis, S., Simons, G., and Stout, W. (1976). “Inequalities for E k(X,Y) when the
  marginals are fixed.” *Zeitschrift für Wahrscheinlichkeitstheorie und Verwandte
  Gebiete*, 36, 285-294. [DOI](https://doi.org/10.1007/BF00532695).
  Extremal monotone couplings for the exchange payoff.
- Beiglböck, M., Henry-Labordère, P., and Penkner, F. (2013). “Model-independent bounds
  for option prices—a mass transport approach.” *Finance and Stochastics*, 17, 477-501.
  [Author version](https://arxiv.org/abs/1106.5929).
  Martingale transport, duality and semi-static hedging interpretation.
- Carr, P., and Madan, D. (1998). “Towards a Theory of Volatility Trading.” In
  *Volatility: New Estimation Techniques for Pricing Derivatives*, Risk Books. Reprinted as
  chapter 12 of *Handbooks in Mathematical Finance: Option Pricing, Interest Rates and Risk
  Management*, Cambridge University Press, 2001.
  [DOI](https://doi.org/10.1017/CBO9780511569708.013).
  Static option replication; this implementation uses its finite piecewise-linear analogue.

The equal-quantile-bin convex-order argument is given directly in `transport.py`:
the sum of the largest k conditional-mean atoms equals n times the corresponding upper
quantile integral. This is an application of majorization, not a new convex-order theorem.
