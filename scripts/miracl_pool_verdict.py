"""The MIRACL replication under the pool-aware verdict.

Both B0 grids, TyDi QA and MIRACL, 330 cells each, with the same bootstrap as
scripts/null_test.py.
"""
import os
import pickle
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from null_test import pool_variance  # noqa: E402

LANGS = ['english', 'indonesian', 'finnish', 'swahili', 'russian', 'arabic',
         'thai', 'telugu', 'bengali', 'korean', 'japanese']
OUT = 'results_miracl/r10_pool_aware_b0.csv'


def load(ds, lang):
    sp = pickle.load(open('candidates/abstention_split_%s_%s.pkl' % (ds, lang), 'rb'))
    sc = pickle.load(open('scores/scores/B0_%s_%s.pkl' % (ds, lang), 'rb'))['scores']
    label = {}
    for e in sp.get('answerable', []):
        label[str(e['query_id'])] = 1
    for e in sp.get('unanswerable', []):
        label[str(e['query_id'])] = 0
    s, y = [], []
    for qid, pmap in sc.items():
        qid = str(qid)
        if qid not in label or not pmap:
            continue
        s.append(max(sorted(pmap.values(), reverse=True)[:10]))
        y.append(label[qid])
    return np.asarray(s, dtype=np.float64), np.asarray(y)


def main():
    if os.path.exists(OUT):
        d = pd.read_csv(OUT)
    else:
        m = pd.read_csv('results_miracl/nb3miracl_replication.csv')
        rows = []
        for ds in ('tydi', 'miracl'):
            data = {l: load(ds, l) for l in LANGS}
            g = m[(m.dataset == ds) & (m.arm == 'const_1.0')]
            for k, (_, r) in enumerate(g.iterrows()):
                s_s, y_s = data[r['source']]
                s_t, y_t = data[r['target']]
                rng = np.random.default_rng([LANGS.index(r['source']),
                                             LANGS.index(r['target']),
                                             int(r['alpha'] * 100),
                                             0 if ds == 'tydi' else 1, 3])
                pv = pool_variance(s_s, y_s, s_t, y_t, r['alpha'], rng)
                rows.append({'dataset': ds, 'source': r['source'],
                             'target': r['target'], 'alpha': r['alpha'],
                             'mean risk': r['mean risk'], 'MC se': r['MC se'],
                             'pool var': pv})
            print('  %s done' % ds, flush=True)
        d = pd.DataFrame(rows)
        d.to_csv(OUT, index=False)

    d['pool'] = d['mean risk'] > d.alpha + 2 * np.sqrt(d['pool var'] + d['MC se'] ** 2)
    d['ratio'] = d['mean risk'] / d.alpha
    rng = np.random.default_rng(42)
    keysets = []
    for _ in range(4000):
        dr = [str(x) for x in rng.choice(LANGS, size=11, replace=True)]
        keysets.append([(a, b) for a in dr for b in dr if a != b])
    per_ds = {}
    for ds, g in d.groupby('dataset'):
        per = {k: v.pool.values.astype(float) for k, v in g.groupby(['source', 'target'])}
        per_ds[ds] = per
        bs = []
        for ks in keysets:
            v = np.concatenate([per[k] for k in ks if k in per])
            bs.append(v.sum() * 330 / len(v))
        br = g[g.pool]
        idx = g.set_index(['alpha', 'source', 'target'])['pool']
        slots = sum(1 for (a, s_, t_) in idx.index if LANGS.index(s_) < LANGS.index(t_))
        with_one = sum(int(b or idx.get((a, t_, s_), False))
                       for (a, s_, t_), b in idx.items()
                       if LANGS.index(s_) < LANGS.index(t_))
        print('%-6s pool-aware %3d of 330 [%.0f, %.0f]  median overshoot %.2f '
              'p90 %.2f  slots with a failing direction %d of %d'
              % (ds, g.pool.sum(), *np.percentile(bs, [2.5, 97.5]),
                 br.ratio.median(), br.ratio.quantile(0.9), with_one, slots))
    diff = []
    for ks in keysets:
        a = np.concatenate([per_ds['miracl'][k] for k in ks if k in per_ds['miracl']])
        b = np.concatenate([per_ds['tydi'][k] for k in ks if k in per_ds['tydi']])
        diff.append((a.sum() - b.sum()) * 330 / len(a))
    print('miracl minus tydi, paired: %+d [%.0f, %.0f]'
          % (d[d.dataset == 'miracl'].pool.sum() - d[d.dataset == 'tydi'].pool.sum(),
             *np.percentile(diff, [2.5, 97.5])))


if __name__ == '__main__':
    main()
