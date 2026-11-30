"""Pooled dev-minus-train differences on MIRACL.

Averages the per-language differences in AUROC and mean score over the eleven
languages. The bootstrap resamples queries within language, origin and class.

Run:  python results_extra/b2_origin_pooled.py   (after provenance.py)
"""
import os

import numpy as np
import pandas as pd

import common

OUT = common.OUT
N_BOOT = 2000


def main():
    p = pd.read_csv(os.path.join(OUT, 'miracl_provenance.csv'))
    groups = {}
    for lang in common.LANGUAGES:
        g = p[p.language == lang]
        groups[lang] = {(o, y): g[(g.origin == o) & (g.y == y)].c_q.values
                        for o in ('train', 'dev') for y in (0, 1)}

    def diffs(gr):
        out = []
        for lang in common.LANGUAGES:
            x = gr[lang]
            out.append([common.auroc(x[('dev', 1)], x[('dev', 0)]) -
                        common.auroc(x[('train', 1)], x[('train', 0)]),
                        x[('dev', 1)].mean() - x[('train', 1)].mean(),
                        x[('dev', 0)].mean() - x[('train', 0)].mean()])
        return np.array(out)

    base = diffs(groups)
    rng = np.random.default_rng(99)
    bs = []
    for _ in range(N_BOOT):
        gr = {l: {k: rng.choice(v, len(v)) for k, v in groups[l].items()} for l in groups}
        bs.append(diffs(gr).mean(axis=0))
    bs = np.array(bs)
    rows = []
    for i, name in enumerate(['AUROC', 'mean c_q answerable', 'mean c_q unanswerable']):
        lo, hi = np.percentile(bs[:, i], [2.5, 97.5])
        rows.append({'quantity': name, 'mean dev-train over languages': base[:, i].mean(),
                     'CI lo': lo, 'CI hi': hi,
                     'languages with dev < train': int((base[:, i] < 0).sum())})
    d = pd.DataFrame(rows)
    d.to_csv(os.path.join(OUT, 'b2_origin_pooled.csv'), index=False)
    print(d.to_string(index=False, float_format=lambda x: '%.3f' % x))


if __name__ == '__main__':
    main()
