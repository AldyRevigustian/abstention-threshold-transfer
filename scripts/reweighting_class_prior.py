"""Negative-class reweighting with class-prior weights.

Estimated and oracle weights, each against run 4's extended frontier and against
doing nothing, plus the oracle paired against the estimate.
"""
import numpy as np

from table1_intervals import LANGS, N_BOOT, SEED, build, by_pair, gather, load, place

N_CELLS = 1980


def main():
    rng = np.random.default_rng(SEED)
    keysets = []
    for _ in range(N_BOOT):
        dr = [str(x) for x in rng.choice(LANGS, size=len(LANGS), replace=True)]
        keysets.append([(s, t) for s in dr for t in dr if s != t])
    base = [(s, t) for s in LANGS for t in LANGS if s != t]

    low = load('results_tydi/nb12tydi_label_frontier.csv')
    high = load('results_tydi/r10_iw_prior.csv')
    consts = build(low, high)
    frozen = by_pair(high, 'const_1.0')
    for arm, lab in (('iw_marginal', 'reweighted, marginal'),
                     ('iw_prior', 'reweighted, neg., prior'),
                     ('iw_prior_oracle', 'reweighted, neg., prior, oracle')):
        place(lab, by_pair(high, arm), frozen, consts, base, keysets)

    po, pe = by_pair(high, 'iw_prior_oracle'), by_pair(high, 'iw_prior')

    def diff(keys):
        a, _ = gather(po, keys)
        b, _ = gather(pe, keys)
        return (a.sum() - b.sum()) * N_CELLS / len(a)

    bs = [diff(k) for k in keysets]
    print('  oracle minus estimate %+.1f [%+.1f, %+.1f]'
          % (diff(base), *np.percentile(bs, [2.5, 97.5])))


if __name__ == '__main__':
    main()
