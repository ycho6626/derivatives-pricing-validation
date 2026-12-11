"""Draw figures/convergence.png: uv run --group figures python scripts/convergence_figure.py"""

from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from pricing.black_scholes import EuropeanOption  # noqa: E402
from pricing.validation import (  # noqa: E402
    GRID_STEPS,
    PATH_COUNTS,
    finite_difference_convergence,
    monte_carlo_convergence,
)

TEXT, SECONDARY, GRID, GUIDE = '#191919', '#666666', '#e6e6e6', '#9c9c9c'
SERIES = {'plain': ('#257de0', 'o'), 'antithetic': ('#f47230', 's'),
          'control variate': ('#00b894', '^')}

plt.rcParams.update({'font.size': 10, 'text.color': TEXT, 'axes.labelcolor': TEXT,
                     'axes.edgecolor': GRID, 'xtick.color': SECONDARY,
                     'ytick.color': SECONDARY, 'axes.titlesize': 11, 'axes.titleweight': 'bold'})
figure, (paths_axis, grid_axis) = plt.subplots(1, 2, figsize=(10, 4), dpi=200)

convergence = monte_carlo_convergence(EuropeanOption('call', 100., 1.), replications=400)
paths = np.array(PATH_COUNTS, dtype=float)
for estimator, study in convergence.items():
    color, marker = SERIES[estimator]
    paths_axis.plot(paths, study['rmse'], color=color, marker=marker, markersize=6, linewidth=1.5,
                    label=estimator)
    paths_axis.annotate(estimator, (paths[-1], study['rmse'][-1]), xytext=(8, 0),
                        textcoords='offset points', va='center', color=TEXT)
reference = convergence['plain']['rmse'][0]*(paths/paths[0])**-.5
paths_axis.plot(paths, reference*1.6, color=GUIDE, linewidth=1, zorder=0)
paths_axis.annotate(r'slope $-1/2$', (paths[1], reference[1]*1.6), xytext=(4, 6),
                    textcoords='offset points', color=SECONDARY)
paths_axis.set(xscale='log', yscale='log', xlabel='Paths', ylabel='RMSE against the closed form',
               title='Monte Carlo, at-the-money call, 400 runs per point')
paths_axis.set_xticks(paths, [f'{int(count):,}' for count in paths])
paths_axis.set_yticks([.02, .05, .1, .2, .5], ['0.02', '0.05', '0.1', '0.2', '0.5'])
paths_axis.set_xlim(paths[0]/1.5, paths[-1]*4.5)

errors = np.abs(finite_difference_convergence()).max(axis=0)
steps = np.array(GRID_STEPS, dtype=float)
grid_axis.plot(steps, errors, color=SERIES['plain'][0], marker='o', markersize=6, linewidth=1.5)
grid_axis.plot(steps, errors[0]*(steps/steps[0])**-2*2.2, color=GUIDE, linewidth=1, zorder=0)
grid_axis.annotate(r'slope $-2$', (steps[1], errors[0]*(steps[1]/steps[0])**-2*2.2), xytext=(4, 6),
                   textcoords='offset points', color=SECONDARY)
grid_axis.set(xscale='log', yscale='log', xlabel='Space steps (equal number of time steps)',
              ylabel='Largest absolute error, six options',
              title='Crank-Nicolson against the closed form')
grid_axis.set_xticks(steps, [f'{int(count)}' for count in steps])
grid_axis.set_yticks([1e-5, 1e-4, 1e-3, 1e-2],
                     [r'$10^{-5}$', r'$10^{-4}$', r'$10^{-3}$', r'$10^{-2}$'])
grid_axis.minorticks_off()

paths_axis.minorticks_off()
for axis in (paths_axis, grid_axis):
    axis.grid(color=GRID, linewidth=.8)
    axis.set_axisbelow(True)
    axis.spines[['top', 'right']].set_visible(False)
paths_axis.legend(frameon=False, loc='lower left')
figure.tight_layout()
output = Path(__file__).resolve().parents[1]/'figures/convergence.png'
output.parent.mkdir(exist_ok=True)
figure.savefig(output, facecolor='white')
print(output)
