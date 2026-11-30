"""Fig. 2 of the paper: breaches against coverage.

The data come from gen_drawio_frontier.py. An inset enlarges the crowded region
around the frozen threshold. Writes fig_frontier.pdf and fig_frontier.svg.
Pass --preview to also write a 300 dpi PNG.
"""
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import ConnectionPatch, Patch, Rectangle  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gen_drawio_frontier import BUDGETS, FRONTIER, FROZEN, OTHER_RUNS, POINTS  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
args = [a for a in sys.argv[1:] if not a.startswith('--')]
OUT = os.path.join(ROOT, args[0] if args else 'fig_frontier')

# Table row order: number, coverage, breaches, family, oracle.
ROWS = [
    (1, 0.597, 967, 'prev', False),   # prevalence, estimated
    (2, 0.484, 646, 'cov', False),    # coverage-anchored
    (3, 0.160, 73, 'cov', False),     # coverage-anchored + DKW
    (4, 0.432, 420, 'cov', False),    # conservative maximum
    (5, 0.446, 431, 'prev', False),   # prevalence, CP bound
    (6, 0.559, 915, 'rw', False),     # reweighted, marginal
    (7, 0.576, 902, 'rw', False),     # reweighted, negative class
    (8, 0.587, 968, 'prev', True),    # prevalence, true pi
    (9, 0.555, 731, 'rw', True),      # reweighted, negative class, true pi
    (10, 0.531, 671, 'gate', False),  # gated prevalence, post hoc
]
# Guard against drift between this table and the draw.io source.
assert sorted((c, b) for _, c, b, _, _ in ROWS) == sorted((c, b) for c, b, _, _ in POINTS)

# Zoomed region and where each number sits (offset in points).
ZX, ZY = (0.522, 0.606), (630, 1030)
MAIN_NUM = {2: (-7, 3), 3: (0, 7), 4: (-7, 2), 5: (7, -3)}
ZOOM_NUM = {1: (7, -2), 6: (-7, 2), 7: (3, -8), 8: (-6, 6), 9: (7, -1), 10: (0, 8)}

# Okabe-Ito, colour-blind safe; families also differ by marker shape.
STYLE = {
    'prev': dict(color='#D55E00', marker='^', ms=4.6, label='Prevalence rescaling'),
    'cov': dict(color='#0072B2', marker='D', ms=3.8, label='Coverage anchoring'),
    'rw': dict(color='#009E73', marker='o', ms=4.2, label='Reweighting'),
    'gate': dict(color='#CC79A7', marker='P', ms=4.6, label='Post-hoc gate'),
}
INK, GREY, BAND, SHADE = '#222222', '#666666', '#C9CDD3', '#0072B2'

plt.rcParams.update({
    'font.family': 'Times New Roman', 'mathtext.fontset': 'stix',
    'font.size': 8, 'axes.labelsize': 8, 'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5,
    'legend.fontsize': 7, 'axes.linewidth': 0.6, 'xtick.major.width': 0.6,
    'ytick.major.width': 0.6, 'xtick.major.size': 2.5, 'ytick.major.size': 2.5,
    'pdf.fonttype': 42, 'svg.fonttype': 'none',
})


def band_of(runs, grid):
    """Min-max envelope of the given runs, where at least two of them overlap."""
    vals = np.array([np.interp(grid, *np.array(r).T, left=np.nan, right=np.nan)
                     for r in runs])
    ok = np.sum(~np.isnan(vals), axis=0) >= 2
    lo = np.where(ok, np.min(np.where(np.isnan(vals), np.inf, vals), axis=0), np.nan)
    hi = np.where(ok, np.max(np.where(np.isnan(vals), -np.inf, vals), axis=0), np.nan)
    return lo, hi


def draw(ax, numbers, scale=1.0, shade=True):
    fx, fy = np.array(FRONTIER).T
    grid = np.linspace(fx.min(), fx.max(), 400)
    lo, hi = band_of(OTHER_RUNS, grid)
    ax.fill_between(grid, lo, hi, color=BAND, lw=0, zorder=1)
    if shade:
        ax.fill_between(fx, 0, fy, color=SHADE, alpha=0.06, lw=0, zorder=0)
    ax.plot(fx, fy, color=INK, lw=0.9, marker='o', ms=1.8, zorder=3)
    # The frozen star sits below the correction markers so none is hidden.
    ax.plot(*FROZEN, marker='*', ms=7.5 * scale, color='white', mec=INK, mew=0.7,
            zorder=4, ls='none')
    for n, c, b, fam, oracle in ROWS:
        st = STYLE[fam]
        ax.plot(c, b, marker=st['marker'], ms=st['ms'] * scale, color=st['color'],
                mfc='white' if oracle else st['color'], mec=st['color'], mew=0.9,
                ls='none', zorder=5)
        if n in numbers:
            ax.annotate(str(n), (c, b), xytext=numbers[n], textcoords='offset points',
                        fontsize=6.8, color=INK, ha='center', va='center', zorder=7)


fig, ax = plt.subplots(figsize=(3.5, 2.15))
draw(ax, MAIN_NUM)

# Labelled recalibration: zero breaches at each budget, label above each square.
label_dx = {25: 0, 50: -2, 100: 0, 200: 7}
for n, cov in BUDGETS:
    ax.plot(cov, 0, marker='s', ms=3.4, color=INK, ls='none', zorder=5, clip_on=False)
    ax.annotate(str(n), (cov, 0), xytext=(label_dx[n], 7), textcoords='offset points',
                fontsize=6.5, color=INK, ha='center', va='center')

ax.text(0.585, 420, 'fewer breaches\nthan baseline', fontsize=6.5, color=SHADE,
        ha='center', va='center', style='italic')
ax.annotate('frozen', FROZEN, xytext=(22, -26), textcoords='offset points',
            fontsize=6.5, color=INK, ha='center', va='center',
            arrowprops=dict(arrowstyle='-', lw=0.5, color=GREY, shrinkA=1, shrinkB=4))

ax.set_xlim(0.14, 0.65)
ax.set_ylim(-30, 1230)
ax.set_xticks([0.2, 0.3, 0.4, 0.5, 0.6])
ax.set_yticks([0, 300, 600, 900, 1200])
ax.set_xlabel('Coverage (share of queries answered)', labelpad=2)
ax.set_ylabel('Breaches (out of 1980 transfers)', labelpad=2)
ax.grid(axis='y', color='#E3E6EA', lw=0.5, zorder=0)
ax.set_axisbelow(True)
for s in ('top', 'right'):
    ax.spines[s].set_visible(False)

# Zoom box on the main plot and the inset in the empty upper-left area.
ax.add_patch(Rectangle((ZX[0], ZY[0]), ZX[1] - ZX[0], ZY[1] - ZY[0], fill=False,
                       ec=GREY, lw=0.5, ls=(0, (2, 2)), zorder=6))
ins = ax.inset_axes([0.11, 0.45, 0.40, 0.53])
draw(ins, ZOOM_NUM, scale=1.25, shade=False)
ins.set_xlim(*ZX)
ins.set_ylim(*ZY)
ins.set_xticks([0.54, 0.57, 0.60])
ins.set_yticks([700, 800, 900, 1000])
ins.tick_params(labelsize=6.3, length=1.8, pad=1)
ins.set_facecolor('white')
for s in ins.spines.values():
    s.set_linewidth(0.5)
    s.set_color(GREY)
# Connectors from the inset's right edge to the zoom box's left edge.
for (iy, by) in ((1, ZY[1]), (0, ZY[0])):
    ax.add_artist(ConnectionPatch(xyA=(1, iy), coordsA=ins.transAxes,
                                  xyB=(ZX[0], by), coordsB=ax.transData,
                                  color=GREY, lw=0.4, ls=(0, (2, 2)), zorder=2))

handles = [
    Line2D([], [], color=INK, lw=0.9, marker='o', ms=1.8,
           label=r'Baseline, rescaled $\alpha$'),
    Patch(color=BAND, label='Baseline, runs 1 to 3'),
] + [
    Line2D([], [], marker=STYLE[f]['marker'], ms=STYLE[f]['ms'], color=STYLE[f]['color'],
           ls='none', label=STYLE[f]['label']) for f in ('prev', 'cov', 'rw', 'gate')
] + [
    Line2D([], [], marker='o', ms=4.2, color=GREY, mfc='white', mew=0.9, ls='none',
           label='Hollow: true prevalence'),
    Line2D([], [], marker='s', ms=3.4, color=INK, ls='none', label='Recalibration, n labels'),
]
ax.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.44, -0.2), ncol=3,
          frameon=False, handlelength=1.4, columnspacing=0.8, handletextpad=0.5,
          labelspacing=0.3, borderaxespad=0)

for ext in ('.pdf', '.svg'):
    fig.savefig(OUT + ext, bbox_inches='tight', pad_inches=0.02)
if '--preview' in sys.argv:
    fig.savefig(OUT + '_preview.png', dpi=300, bbox_inches='tight', pad_inches=0.02)
print('wrote', OUT + '.pdf')
