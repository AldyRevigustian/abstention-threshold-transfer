"""Recover the MIRACL split (train or dev) of every MIRACL query.

Also records whether a human judged each candidate passage. The NB1_miracl_build
builder is rerun from the notebook cell, and its output is checked against the
stored split before use.

Output: results_extra/miracl_provenance.csv, one row per query.

Run:  python results_extra/provenance.py
"""
import gc
import json
import os
import pickle
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

import common

NB1 = 'miracl/NB1_miracl_build.ipynb'
OUT_CSV = os.path.join(common.OUT, 'miracl_provenance.csv')


def nb1_namespace():
    ns = {'json': json, 'pickle': pickle, 'random': random, 'Path': Path,
          'defaultdict': defaultdict, 'np': np, 'pd': pd, '_PREPARED': {}}
    common.nb_config(NB1, ns)
    common.nb_exec(NB1, ['#@title Code: helpers'], ns)
    src = common.nb_source(NB1, '# Cell: The builder')
    src = src.split('\nsplits, drops = {}, {}')[0]
    hook = '    total_distractors = max('
    assert src.count(hook) == 1
    src = src.replace(hook, '    _PREPARED[lang] = prepared\n' + hook)
    exec(compile(src, NB1 + ':builder', 'exec'), ns)
    return ns


def language(ns, lang):
    cache = pickle.load(open(os.path.join(common.CANDIDATES, 'miracl_pool_%s.pkl' % lang), 'rb'))
    ns['caches'] = {lang: cache}
    split, drops = ns['build_language'](lang)
    stored = pickle.load(open(os.path.join(common.CANDIDATES,
                                           'abstention_split_miracl_%s.pkl' % lang), 'rb'))
    assert split == stored, 'rebuilt split differs from the stored pickle: %s' % lang
    prepared = ns['_PREPARED'][lang]

    by_article = defaultdict(list)
    for docid in cache['passages']:
        by_article[ns['article_of'](docid)].append(docid)
    for v in by_article.values():
        v.sort()

    sc = pickle.load(open(os.path.join(common.SCORES, 'B0_miracl_%s.pkl' % lang), 'rb'))
    rows = []
    for label, group in ((1, 'answerable'), (0, 'unanswerable')):
        for e in split[group]:
            pos = int(e['query_id'].rsplit('_', 1)[1])
            query, gold_text, _ = prepared[pos]
            assert query['query'] == e['query']
            judged, _topup = ns['distractor_pool'](query, cache, by_article)
            jt = {ns['passage_text'](cache['passages'][d]) for d in judged}
            flags = []                           # 'gold', 'judged', 'unjudged'
            for txt, sel in zip(e['passages'], e['is_selected']):
                flags.append('gold' if sel else ('judged' if txt in jt else 'unjudged'))
            pm = sc['scores'].get(e['query_id'])
            if not pm:
                continue
            s = np.array([pm['%s_p%d' % (e['query_id'], i)] for i in range(len(flags))])
            top = int(np.argmax(s))
            fj = np.array([f == 'judged' for f in flags])
            fu = np.array([f == 'unjudged' for f in flags])
            rows.append({'language': lang, 'query_id': e['query_id'],
                         'miracl key': query['key'], 'origin': query['key'].split(':')[0],
                         'y': label, 'c_q': float(sc['c_q'][e['query_id']]),
                         'n judged distractors': int(fj.sum()),
                         'n unjudged distractors': int(fu.sum()),
                         'top passage': flags[top],
                         'max judged score': float(s[fj].max()) if fj.any() else np.nan,
                         'max unjudged score': float(s[fu].max()) if fu.any() else np.nan})
    del cache, stored, sc
    ns['_PREPARED'].clear()
    gc.collect()
    return rows, drops


def main():
    ns = nb1_namespace()
    rows, meta = [], []
    for lang in common.LANGUAGES:
        r, drops = language(ns, lang)
        rows += r
        meta.append({'language': lang, 'queries': len(r),
                     'judged share (NB1)': drops['judged_share']})
        print('  %-11s rebuilt and identical to the stored split, %d queries'
              % (lang, len(r)), flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(OUT_CSV, index=False)
    pd.DataFrame(meta).to_csv(os.path.join(common.OUT, 'miracl_provenance_check.csv'),
                              index=False)
    print(d.groupby(['language', 'origin', 'y']).size().unstack([1, 2]))


if __name__ == '__main__':
    main()
