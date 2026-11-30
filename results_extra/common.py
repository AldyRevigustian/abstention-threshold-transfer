"""Shared read-only helpers for the analyses in this folder.

Functions come from scripts/run_judge.py and scripts/null_test.py. Notebook
code is run from the stored notebook cells, so it is not copied here.
"""
import json
import os
import sqlite3
import sys

sys.dont_write_bytecode = True          # do not drop __pycache__ into scripts/

import numpy as np
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, 'results_extra')
CANDIDATES = os.path.join(ROOT, 'candidates')
SCORES = os.path.join(ROOT, 'scores', 'scores')
NB_DIR = os.path.join(ROOT, 'CrossLingualAbstention', 'notebooks')

sys.path.insert(0, os.path.join(ROOT, 'scripts'))
import run_judge  # noqa: E402
from run_judge import load_split, sample_ids, crc_threshold, LANGUAGES  # noqa: E402,F401

ALPHAS = [0.05, 0.10, 0.20]
MODELS = ['gemini-3.5-flash-lite', 'gemini-3.1-flash-lite']
DATASETS = ['tydi', 'miracl']


def judge_db():
    path = os.path.join(ROOT, 'judgements', 'judge.db').replace('\\', '/')
    return sqlite3.connect('file:%s?mode=ro' % path, uri=True)


def judged(db, model, ds, lang, rows):
    """qid -> verdict for the queries the paper's protocol judged: the
    sample_ids draw intersected with what is in the database."""
    have = dict(db.execute('SELECT qid, verdict FROM judgement WHERE model=? AND '
                           'dataset=? AND lang=?', (model, ds, lang)).fetchall())
    return {q: have[q] for q in sample_ids(rows) if q in have}


# ------------------------------------------------------------ notebook code
def nb_source(relpath, title):
    """Source of the first code cell of a stored notebook whose first line
    contains `title`."""
    nb = json.load(open(os.path.join(NB_DIR, relpath), encoding='utf-8'))
    for c in nb['cells']:
        if c['cell_type'] != 'code':
            continue
        src = ''.join(c['source'])
        if title in src.splitlines()[0]:
            return src
    raise KeyError('%s: no cell titled %r' % (relpath, title))


def nb_exec(relpath, titles, ns):
    """Execute the named cells of a notebook into the dict `ns`."""
    for t in titles:
        exec(compile(nb_source(relpath, t), '%s:%s' % (relpath, t), 'exec'), ns)
    return ns


def nb_config(relpath, ns):
    """Run the notebook's configuration cell with its Drive paths pointed at the
    local repository. Only the path lines differ from the stored cell."""
    src = nb_source(relpath, '#@title Setup: configuration')
    lines = []
    for line in src.splitlines():
        s = line.strip()
        if s.startswith('os.makedirs') or '.mkdir(' in s:
            continue
        if s.startswith('BASE_DIR'):
            line = 'BASE_DIR = %r' % ROOT
        if s.startswith('CANDIDATES_DIR') or s.startswith('CANDIDATE_DIR'):
            line = line.split('=')[0] + '= %r' % CANDIDATES
        elif s.startswith('SCORES_DIR'):
            line = line.split('=')[0] + '= %r' % SCORES
        elif s.startswith('RESULTS_DIR'):
            line = line.split('=')[0] + '= %r' % OUT
        lines.append(line)
    exec(compile('\n'.join(lines), relpath + ':config', 'exec'), ns)
    return ns


# ----------------------------------------------------------------- statistics
def auroc(pos, neg):
    """Pr[score of a positive > score of a negative], ties counted half."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if len(pos) == 0 or len(neg) == 0:
        return float('nan')
    r = stats.rankdata(np.concatenate([pos, neg]))
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2)
                 / (len(pos) * len(neg)))


def clopper_pearson(k, n, level=0.95):
    if n == 0:
        return (float('nan'), float('nan'))
    a = 1 - level
    lo = 0.0 if k == 0 else stats.beta.ppf(a / 2, k, n - k + 1)
    hi = 1.0 if k == n else stats.beta.ppf(1 - a / 2, k + 1, n - k)
    return (float(lo), float(hi))


def fmt_ci(lo, hi, d=3):
    return '[%.*f, %.*f]' % (d, lo, d, hi)
