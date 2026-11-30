"""Overshoot frontier points per run, in the order of Table I.
"""
import sys

sys.path.insert(0, 'scripts')
import overshoot_vs_frontier as M  # noqa: E402

base = [(s, t) for s in M.LANGS for t in M.LANGS if s != t]
runs = [
    ('1', M.load('results_tydi/nb10tydi_constant_frontier.csv'),
     M.load('results_tydi/run_a_extended_grid.csv')),
    ('2', M.load('results_tydi/nb11tydi_invariance_arms.csv'), None),
    ('3', M.load('results_tydi/nb13tydi_guaranteed_rotation.csv'), None),
    ('4', M.load('results_tydi/nb12tydi_label_frontier.csv'),
     M.load('results_tydi/r10_iw_prior.csv')),
]
for name, low, high in runs:
    gc, ge = M.frontier(M.consts(low, high), base)
    print('run %s: %s' % (name, ', '.join('(%.3f, %.2f)' % p for p in zip(gc, ge))))
