"""The MIRACL replication and its pool-aware verdict, run on any score data.

The rotation is the cell of NB3_miracl_replication, run unchanged. The pool
variance and the counting follow scripts/miracl_pool_verdict.py.
"""
import os
import pickle
import time

import numpy as np
import pandas as pd

import common
from null_test import pool_variance

NB3 = 'miracl/NB3_miracl_replication.ipynb'
LANGS = common.LANGUAGES


def nb3_namespace():
    ns = {'os': os, 'pickle': pickle, 'time': time, 'np': np, 'pd': pd}
    common.nb_config(NB3, ns)
    common.nb_exec(NB3, ['#@title Code: the NB12 protocol, copied unchanged',
                         '#@title Code: loading'], ns)
    return ns


def load_data(ns, datasets=('tydi', 'miracl')):
    """data[(ds, 'B0', lang)] = (s, y), in the notebook loader's order."""
    return {(ds, 'B0', l): ns['load_cq'](ds, 'B0', l)
            for ds in datasets for l in LANGS}


def run_rotation(ns, data, datasets, out_dir):
    """Execute the notebook's rotation cell on `data`. Returns the replication
    table. The cell writes its two CSVs into out_dir."""
    os.makedirs(out_dir, exist_ok=True)
    ns = dict(ns)
    ns.update({'data': data, 'DATASETS': list(datasets), 'RESULTS_DIR': out_dir,
               'PAIRS': [(a, b) for a in LANGS for b in LANGS if a != b]})
    common.nb_exec(NB3, ['# Cell: The full rotation, both datasets'], ns)
    return ns['rep']


def pool_vars(rep, data, cache_path=None):
    """miracl_pool_verdict: pool variance for every frozen-threshold cell."""
    if cache_path and os.path.exists(cache_path):
        return pd.read_csv(cache_path)
    rows = []
    for ds in sorted(rep.dataset.unique()):
        g = rep[(rep.dataset == ds) & (rep.arm == 'const_1.0')]
        for _, r in g.iterrows():
            s_s, y_s = data[(ds, 'B0', r['source'])]
            s_t, y_t = data[(ds, 'B0', r['target'])]
            rng = np.random.default_rng([LANGS.index(r['source']),
                                         LANGS.index(r['target']),
                                         int(r['alpha'] * 100),
                                         0 if ds == 'tydi' else 1, 3])
            pv = pool_variance(s_s, y_s, s_t, y_t, r['alpha'], rng)
            rows.append({'dataset': ds, 'source': r['source'],
                         'target': r['target'], 'alpha': r['alpha'],
                         'mean risk': r['mean risk'], 'MC se': r['MC se'],
                         'pool var': pv})
        print('  pool variance %s done' % ds, flush=True)
    d = pd.DataFrame(rows)
    if cache_path:
        d.to_csv(cache_path, index=False)
    return d


def summarise(d, n_boot=4000, seed=42):
    """Per dataset: failures (pool-aware), breaches (fixed-pool), the language
    bootstrap interval for the failure count, median and p90 failure ratio."""
    d = d.copy()
    d['fail'] = d['mean risk'] > d.alpha + 2 * np.sqrt(d['pool var'] + d['MC se'] ** 2)
    d['breach'] = d['mean risk'] > d.alpha + 2 * d['MC se']
    d['ratio'] = d['mean risk'] / d.alpha
    rng = np.random.default_rng(seed)
    keysets = []
    for _ in range(n_boot):
        dr = [str(x) for x in rng.choice(LANGS, size=11, replace=True)]
        keysets.append([(a, b) for a in dr for b in dr if a != b])
    out, per_ds = [], {}
    for ds, g in d.groupby('dataset'):
        per = {k: v.fail.values.astype(float) for k, v in g.groupby(['source', 'target'])}
        per_ds[ds] = per
        bs = []
        for ks in keysets:
            v = np.concatenate([per[k] for k in ks if k in per])
            bs.append(v.sum() * 330 / len(v))
        f = g[g.fail]
        lo, hi = np.percentile(bs, [2.5, 97.5])
        out.append({'dataset': ds, 'cells': len(g), 'failures': int(g.fail.sum()),
                    'fail lo': lo, 'fail hi': hi, 'breaches': int(g.breach.sum()),
                    'median failure ratio': float(f.ratio.median()) if len(f) else np.nan,
                    'p90 failure ratio': float(f.ratio.quantile(0.9)) if len(f) else np.nan,
                    'failures a=0.05': int(g[g.alpha == 0.05].fail.sum()),
                    'failures a=0.10': int(g[g.alpha == 0.10].fail.sum()),
                    'failures a=0.20': int(g[g.alpha == 0.20].fail.sum())})
    return pd.DataFrame(out), d, per_ds, keysets


def paired_diff(per_a, per_b, keysets):
    diff = []
    for ks in keysets:
        a = np.concatenate([per_a[k] for k in ks if k in per_a])
        b = np.concatenate([per_b[k] for k in ks if k in per_b])
        diff.append((a.sum() - b.sum()) * 330 / len(a))
    return np.percentile(diff, [2.5, 97.5])
