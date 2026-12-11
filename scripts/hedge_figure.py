"""Draw figures/martingale_hedge.png: uv run --group figures python scripts/hedge_figure.py"""

import math
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from pricing.validation import (  # noqa: E402
    FORWARD_START,
    MARKET,
    MARTINGALE_ATOMS,
    martingale_hedges,
    martingale_problem,
)

TEXT, SECONDARY, GRID = '#191919', '#666666', '#e6e6e6'
COLORS = {'upper': '#257de0', 'lower': '#f47230'}
LABELS = {'upper': 'superhedge (upper bound)', 'lower': 'subhedge (lower bound)'}

plt.rcParams.update({'font.size': 10, 'text.color': TEXT, 'axes.labelcolor': TEXT,
                     'axes.edgecolor': GRID, 'xtick.color': SECONDARY,
                     'ytick.color': SECONDARY, 'axes.titlesize': 11, 'axes.titleweight': 'bold'})
figure, axes = plt.subplots(1, 3, figsize=(13, 4), dpi=200)

first_atoms, second_atoms, cost = martingale_problem(MARTINGALE_ATOMS[-1])
first_forward, second_forward = (
    MARKET.spot*math.exp((MARKET.rate - MARKET.dividend_yield)*t) for t in FORWARD_START)
first_prices, second_prices = first_forward*first_atoms, second_forward*second_atoms
shown_first = (first_prices > 60) & (first_prices < 160)
shown_second = (second_prices > 60) & (second_prices < 160)

# Static legs: present values per straddle of the option portfolios with cash
hedges = martingale_hedges()
for bound in ('upper', 'lower'):
    hedge = hedges[bound]
    axes[0].plot(first_prices[shown_first], hedge.first_payoff[shown_first], color=COLORS[bound],
                 linewidth=1.5, label=LABELS[bound])
    axes[1].plot(second_prices[shown_second], hedge.second_payoff[shown_second],
                 color=COLORS[bound], linewidth=1.5, label=LABELS[bound])
axes[0].set(title=r'Options expiring at $T_1$', xlabel=r'$S(T_1)$',
            ylabel='Payoff, present value')
axes[1].set(title=r'Options expiring at $T_2$ and cash', xlabel=r'$S(T_2)$',
            ylabel='Payoff, present value')

# Whole portfolio against the straddle for the grid point S(T1) nearest 100
row = int(np.argmin(np.abs(first_prices - 100)))
for bound in ('upper', 'lower'):
    hedge = hedges[bound]
    portfolio = (hedge.first_payoff[row] + hedge.second_payoff
                 + hedge.delta[row]*(second_atoms - first_atoms[row]))
    axes[2].plot(second_prices[shown_second], portfolio[shown_second], color=COLORS[bound],
                 linewidth=1.5, label=LABELS[bound])
axes[2].plot(second_prices[shown_second], cost[row][shown_second], color=TEXT, linewidth=1.2,
             label=r'straddle $|S(T_2) - S(T_1)|$')
axes[2].set(title=rf'Grid portfolio at $S(T_1)$ = {first_prices[row]:.1f}', xlabel=r'$S(T_2)$',
            ylabel='Payoff, present value')

for axis in axes:
    axis.grid(color=GRID, linewidth=.8)
    axis.set_axisbelow(True)
    axis.spines[['top', 'right']].set_visible(False)
axes[0].legend(frameon=False, loc='lower center')
axes[2].legend(frameon=False, loc='upper center')
figure.text(.5, .015, 'Lines connect grid values; interpolation is not a certified hedge.',
            ha='center', fontsize=9, color=SECONDARY)
figure.tight_layout(rect=(0, .06, 1, 1))
output = Path(__file__).resolve().parents[1]/'figures/martingale_hedge.png'
figure.savefig(output, facecolor='white')
print(output)
