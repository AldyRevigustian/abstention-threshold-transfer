# -*- coding: utf-8 -*-
"""Run a real LLM judge over the calibration queries, locally.

The split and score files are read from this repository, so no Colab is
needed. State is kept in `judgements/judge.db`: every judgement, per-key usage
per model per day, and the thinking setting of each model. A run can stop and
resume at any call.

Keys are read from `secrets/gemini_keys.txt`, one per line as `label key`.
Keep that folder out of git. The database stores only a short fingerprint of
each key.

    python scripts/run_judge.py --keys          # which keys are live
    python scripts/run_judge.py --plan          # quota arithmetic, no calls
    python scripts/run_judge.py --smoke         # 4 calls, check the setup
    python scripts/run_judge.py                 # judge, stopping at the quota
    python scripts/run_judge.py --report        # analyse, no calls

Flash Lite is the default because its daily quota is much larger than Flash,
and it is the cheap model a practitioner would use to label data.
"""
import argparse
import hashlib
import io
import json
import os
import random
import sqlite3
import sys
import time
import urllib.error
import urllib.request

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CANDIDATES = os.path.join(ROOT, 'candidates')
SCORES = os.path.join(ROOT, 'scores', 'scores')
RESULTS = os.path.join(ROOT, 'results_miracl')
JUDGE_DIR = os.path.join(ROOT, 'judgements')
DB_PATH = os.path.join(JUDGE_DIR, 'judge.db')
KEYS_FILE = os.path.join(ROOT, 'secrets', 'gemini_keys.txt')

DEFAULT_MODEL = 'gemini-3.5-flash-lite'

# Free-tier limits per key, from AI Studio.
QUOTA = {
    'gemini-3.5-flash-lite': {'rpm': 15, 'rpd': 500},
    'gemini-3.1-flash-lite': {'rpm': 15, 'rpd': 500},
    'gemini-2.5-flash-lite': {'rpm': 10, 'rpd': 20},
    'gemini-3.8-flash': {'rpm': 5, 'rpd': 20},
    'gemini-3.7-flash': {'rpm': 5, 'rpd': 20},
    'gemini-3.6-flash': {'rpm': 5, 'rpd': 20},
    'gemini-3.5-flash': {'rpm': 5, 'rpd': 20},
    'gemini-2.5-flash': {'rpm': 5, 'rpd': 20},
}
DEFAULT_QUOTA = {'rpm': 5, 'rpd': 20}

LANGUAGES = ['english', 'indonesian', 'finnish', 'swahili', 'russian', 'arabic',
             'thai', 'telugu', 'bengali', 'korean', 'japanese']
# The judged pool has to be several times the largest calibration draw, or the
# resampling is a fiction: with a pool of 100 and a draw of 49, every split sees
# nearly the same queries, whatever is unrepresentative about that one pool is
# baked into every split, and the Monte-Carlo standard error computed across
# splits understates the real uncertainty. Measured on the first run, the pool of
# 100 for Finnish came out at prevalence 0.710 against a population 0.605, which
# is 2.15 standard errors, and Finnish then accounted for five of the nine
# apparent breaches. A larger pool both varies more and sits closer to the
# population it is drawn from.
N_JUDGE = 250
ALPHAS = [0.05, 0.10, 0.20]
CAL_SIZES = [24, 49]
N_SPLITS = 60
SEED = 42

SAFETY_MARGIN = 0.96
MAX_OUTPUT_TOKENS = 16
MAX_RETRIES = 4
PASSAGE_CHARS = 1200

PROMPT = """You are grading a retrieval system.

Question:
{query}

Retrieved passage:
{passage}

Does this passage contain the answer to the question?

Rules:
- Judge only the passage shown. Do not use outside knowledge.
- Being on the same topic is not enough. The passage must answer the question.
- If you are unsure, answer no.

Reply with exactly one word: yes or no."""

# Which thinking setting yields an answer is model-specific, and the families
# disagree in opposite directions. Measured, one short prompt each:
#
#                            gemini-3.5-flash-lite     gemini-3.8-flash
#   thinkingBudget: 0        HTTP 400                  HTTP 400
#   thinkingLevel: minimal   answers                   HTTP 400, unsupported
#   thinkingLevel: low       empty, MAX_TOKENS         answers
#   no thinkingConfig        answers                   empty, MAX_TOKENS
#
# The empty rows are the danger: reasoning tokens come out of the same output
# budget as the answer, so the model thinks until nothing is left and returns no
# text, with no error to notice. Rather than hard-code a table that goes stale on
# the next model, the setting is probed once with the real prompt and cached.
THINKING_OPTIONS = [{'thinkingLevel': 'minimal'}, {'thinkingLevel': 'low'},
                    None, {'thinkingLevel': 'medium'}]


def endpoint(model):
    return ('https://generativelanguage.googleapis.com/v1beta/models/'
            '%s:generateContent' % model)


def fp(key):
    return hashlib.sha256(key.encode()).hexdigest()[:12]


def today():
    return time.strftime('%Y-%m-%d')


# ------------------------------------------------------------------ database
SCHEMA = """
CREATE TABLE IF NOT EXISTS judgement (
    model    TEXT NOT NULL,
    dataset  TEXT NOT NULL,
    lang     TEXT NOT NULL,
    qid      TEXT NOT NULL,
    verdict  INTEGER NOT NULL,
    key_fp   TEXT,
    ts       REAL,
    PRIMARY KEY (model, dataset, lang, qid)
);
CREATE TABLE IF NOT EXISTS key_usage (
    key_fp   TEXT NOT NULL,
    label    TEXT,
    model    TEXT NOT NULL,
    day      TEXT NOT NULL,
    calls    INTEGER NOT NULL DEFAULT 0,
    retired  INTEGER NOT NULL DEFAULT 0,
    last_ts  REAL NOT NULL DEFAULT 0,
    PRIMARY KEY (key_fp, model, day)
);
CREATE TABLE IF NOT EXISTS model_config (
    model    TEXT PRIMARY KEY,
    thinking TEXT,
    ts       REAL
);
"""


def connect():
    os.makedirs(JUDGE_DIR, exist_ok=True)
    db = sqlite3.connect(DB_PATH, timeout=30)
    db.executescript(SCHEMA)
    db.commit()
    return db


# ---------------------------------------------------------------------- keys
def read_keys():
    """[(label, key)] from the env, else the gitignored keys file."""
    raw = os.environ.get('GEMINI_API_KEYS') or os.environ.get('GEMINI_API_KEY')
    if raw:
        return [('env%d' % i, k.strip())
                for i, k in enumerate(raw.replace('\n', ',').split(','))
                if k.strip()]
    if not os.path.isfile(KEYS_FILE):
        sys.exit('No keys. Create %s with one "label key" per line, or set '
                 'GEMINI_API_KEYS.' % os.path.relpath(KEYS_FILE, ROOT))
    out, seen = [], set()
    for line in io.open(KEYS_FILE, encoding='utf-8'):
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        parts = line.split()
        label, key = (parts[0], parts[-1]) if len(parts) > 1 else (parts[0][:8], parts[0])
        if key not in seen:                 # a duplicate key is one quota
            seen.add(key)
            out.append((label, key))
    if not out:
        sys.exit('%s has no keys in it.' % os.path.relpath(KEYS_FILE, ROOT))
    return out


class KeyPool(object):
    """Fair rotation across keys, respecting each key's own RPM and RPD.

    Fair means least-used-today first, not round-robin: a key that was spent
    yesterday and a fresh one should not be drained at the same rate, and a run
    interrupted halfway should resume without over-spending whichever key
    happened to be next in line.
    """

    def __init__(self, db, keys, model):
        q = QUOTA.get(model, DEFAULT_QUOTA)
        self.db, self.model = db, model
        self.rpm, self.rpd = q['rpm'], int(q['rpd'] * SAFETY_MARGIN)
        self.keys = {fp(k): k for _, k in keys}
        self.labels = {fp(k): lab for lab, k in keys}
        for f, lab in self.labels.items():
            db.execute('INSERT OR IGNORE INTO key_usage (key_fp,label,model,day)'
                       ' VALUES (?,?,?,?)', (f, lab, model, today()))
        db.commit()

    def _state(self):
        cur = self.db.execute(
            'SELECT key_fp, calls, retired, last_ts FROM key_usage '
            'WHERE model=? AND day=?', (self.model, today()))
        return {r[0]: {'calls': r[1], 'retired': r[2], 'last': r[3]}
                for r in cur.fetchall()}

    def remaining(self):
        st = self._state()
        return sum(max(0, self.rpd - s['calls'])
                   for f, s in st.items() if not s['retired'] and f in self.keys)

    def acquire(self):
        st = self._state()
        live = [(s['calls'], s['last'], f) for f, s in st.items()
                if f in self.keys and not s['retired'] and s['calls'] < self.rpd]
        if not live:
            return None, None
        live.sort()                                  # fewest calls today first
        _, last, f = live[0]
        wait = (60.0 / self.rpm) - (time.time() - last)
        if wait > 0:
            time.sleep(wait)
        return f, self.keys[f]

    def record(self, f):
        self.db.execute('UPDATE key_usage SET calls=calls+1, last_ts=? '
                        'WHERE key_fp=? AND model=? AND day=?',
                        (time.time(), f, self.model, today()))
        self.db.commit()

    def retire(self, f, why=''):
        self.db.execute('UPDATE key_usage SET retired=1 WHERE key_fp=? AND '
                        'model=? AND day=?', (f, self.model, today()))
        self.db.commit()
        print('    key %s (%s) retired for today%s'
              % (f, self.labels.get(f, '?'), (': ' + why) if why else ''))

    def summary(self):
        st = self._state()
        rows = []
        for f in self.keys:
            s = st.get(f, {'calls': 0, 'retired': 0})
            rows.append('    %-18s %-12s %4d / %d%s'
                        % (self.labels.get(f, '?'), f, s['calls'], self.rpd,
                           '  retired' if s['retired'] else ''))
        return '\n'.join(rows)


# ------------------------------------------------------------------- the API
class Throttled(Exception):
    """This key is out of quota for now; the pool should move to another."""


def _call(key, model, text, thinking):
    cfg = {'temperature': 0.0, 'maxOutputTokens': MAX_OUTPUT_TOKENS}
    if thinking:
        cfg['thinkingConfig'] = thinking
    body = json.dumps({'contents': [{'parts': [{'text': text}]}],
                       'generationConfig': cfg}).encode('utf-8')
    req = urllib.request.Request('%s?key=%s' % (endpoint(model), key), data=body,
                                 headers={'Content-Type': 'application/json'})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            out = json.loads(r.read())
    except urllib.error.HTTPError as e:
        detail = e.read().decode('utf-8', 'ignore')[:220]
        if e.code == 429:
            raise Throttled(detail)
        raise RuntimeError('HTTP %d: %s' % (e.code, detail))
    cand = (out.get('candidates') or [{}])[0]
    parts = (cand.get('content') or {}).get('parts') or []
    t = ''.join(p.get('text', '') for p in parts).strip().lower()
    return 1 if t.startswith('yes') else (0 if t.startswith('no') else None)


def thinking_for(db, key, model, verbose=True):
    """The thinking setting this model answers under, probed once and stored.

    Probed with the real prompt, not a toy one: a longer prompt provokes more
    reasoning, so a setting that answers a two-line question can still return
    nothing on the prompt actually used."""
    row = db.execute('SELECT thinking FROM model_config WHERE model=?',
                     (model,)).fetchone()
    if row:
        return json.loads(row[0]) if row[0] else None

    probe_yes = PROMPT.format(query='What is the capital of France?',
                              passage='Paris is the capital of France.')
    probe_no = PROMPT.format(query='What is the capital of France?',
                             passage='Rice is a staple food in many countries.')
    for cfg in THINKING_OPTIONS:
        try:
            if _call(key, model, probe_yes, cfg) == 1 and \
               _call(key, model, probe_no, cfg) == 0:
                db.execute('INSERT OR REPLACE INTO model_config VALUES (?,?,?)',
                           (model, json.dumps(cfg) if cfg else None, time.time()))
                db.commit()
                if verbose:
                    print('  thinking setting for %s: %s' % (model, cfg))
                return cfg
        except (Throttled, RuntimeError):
            continue
    sys.exit('No thinking setting made %s answer both probes. Raise '
             'MAX_OUTPUT_TOKENS or add an option to THINKING_OPTIONS.' % model)


def ask_judge(key, model, thinking, query, passage):
    """Retry anything transient. The network failures worth surviving are not
    all URLError subclasses: http.client.RemoteDisconnected, raised when the
    server closes the connection without answering, is not one, and letting it
    escape killed two worker threads outright on the first threaded run."""
    for attempt in range(MAX_RETRIES):
        try:
            return _call(key, model, PROMPT.format(
                query=query, passage=passage[:PASSAGE_CHARS]), thinking)
        except Throttled:
            raise
        except RuntimeError as e:
            if '429' in str(e) or '500' in str(e) or '503' in str(e):
                time.sleep(2 ** attempt)
                continue
            raise
        except Exception:               # transport-level: retry, never die
            time.sleep(2 ** attempt)
    return None


# ------------------------------------------------------------------ the data
def load_pickle(path):
    import pickle
    with open(path, 'rb') as f:
        return pickle.load(f)


def load_split(ds, lang):
    """query_id -> query, the passage the system would serve, truth, score."""
    sp = load_pickle(os.path.join(CANDIDATES,
                                  'abstention_split_%s_%s.pkl' % (ds, lang)))
    sc = load_pickle(os.path.join(SCORES, 'B0_%s_%s.pkl' % (ds, lang)))
    per_passage, c_q = sc['scores'], sc['c_q']
    rows = {}
    for label, group in ((1, 'answerable'), (0, 'unanswerable')):
        for e in sp.get(group, []):
            qid = str(e['query_id'])
            if qid not in per_passage:
                continue
            pmap = per_passage[qid]
            best_pid = max(pmap, key=pmap.get)
            idx = int(best_pid.rsplit('_p', 1)[1])
            rows[qid] = {'query': e['query'], 'passage': e['passages'][idx],
                         'y': label, 'c_q': float(c_q[qid])}
    return rows


def sample_ids(rows):
    rng = random.Random(SEED)
    qids = sorted(rows)
    rng.shuffle(qids)
    return qids[:N_JUDGE]


def cached(db, model, ds, lang):
    cur = db.execute('SELECT qid, verdict FROM judgement WHERE model=? AND '
                     'dataset=? AND lang=?', (model, ds, lang))
    return dict(cur.fetchall())


def crc_threshold(scores_cal, labels_cal, alpha, B=1.0):
    scores_cal = np.asarray(scores_cal, dtype=np.float64)
    labels_cal = np.asarray(labels_cal)
    n = len(scores_cal)
    if n == 0 or alpha <= 0:
        return float('inf')
    bound = ((n + 1) * alpha - B) / n
    if bound < 0:
        return float('inf')
    order = np.argsort(scores_cal, kind='mergesort')
    s_sorted = scores_cal[order]
    bad = (labels_cal[order] == 0).astype(np.float64)
    suffix = np.concatenate([np.cumsum(bad[::-1])[::-1], [0.0]])
    uniq = np.unique(s_sorted)
    idx = np.searchsorted(s_sorted, uniq, side='left')
    ok = np.nonzero(suffix[idx] / n <= bound)[0]
    return float(uniq[ok[0]]) if len(ok) else float('inf')


# ----------------------------------------------------------------- commands
def cmd_keys(model):
    keys = read_keys()
    print('%-20s %-12s %s' % ('label', 'fingerprint', 'status'))
    print('-' * 56)
    live = 0
    for label, k in keys:
        try:
            v = _call(k, model, 'Reply with exactly one word: yes', None)
            print('%-20s %-12s live (%s)' % (label, fp(k), v))
            live += 1
        except Throttled:
            print('%-20s %-12s rate limited, but valid' % (label, fp(k)))
            live += 1
        except RuntimeError as e:
            print('%-20s %-12s %s' % (label, fp(k), str(e)[:40]))
    q = QUOTA.get(model, DEFAULT_QUOTA)
    print('\n%d of %d keys usable -> %d calls per day on %s.'
          % (live, len(keys), live * int(q['rpd'] * SAFETY_MARGIN), model))


def cmd_smoke(db, model):
    keys = read_keys()
    th = thinking_for(db, keys[0][1], model)
    cases = [('What is the capital of France?',
              'Paris is the capital and most populous city of France.', 1),
             ('What is the capital of France?',
              'France is a country in Western Europe known for its wine.', 0),
             ('When was the Eiffel Tower completed?',
              'The Eiffel Tower was completed in 1889 for the World Fair.', 1),
             ('When was the Eiffel Tower completed?',
              'The Eiffel Tower stands on the Champ de Mars in Paris.', 0)]
    ok = 0
    for q, p, want in cases:
        got = ask_judge(keys[0][1], model, th, q, p)
        ok += (got == want)
        print('  %s expected %d, got %s   %s'
              % ('OK ' if got == want else 'XX ', want, got, q[:42]))
    print('\n%d of %d correct.' % (ok, len(cases)))
    if ok == len(cases):
        print('Plumbing verified.')
    elif any(ask_judge(keys[0][1], model, th, q, p) is None
             for q, p, _ in cases[:1]):
        print('Some calls returned None, meaning no parseable text came back. '
              'Raise MAX_OUTPUT_TOKENS or check the thinking setting.')
    else:
        print('The plumbing works; the judge is simply imperfect, which is the '
              'thing this measures.')


def cmd_judge(db, model, datasets):
    """One worker thread per key.

    The limit that actually bound the first run was neither the rate nor the
    daily quota but the round trip: calls issued one after another reached about
    35 a minute while twelve keys allow 180. Each thread owns one key, paces
    itself against that key's own RPM, and takes the next item off a shared
    queue, so the latency of one call overlaps the others.
    """
    import queue
    import threading

    keys = read_keys()
    pool = KeyPool(db, keys, model)
    th = thinking_for(db, keys[0][1], model)
    q = QUOTA.get(model, DEFAULT_QUOTA)

    work = queue.Queue()
    splits = {}
    for ds in datasets:
        for lang in LANGUAGES:
            rows = load_split(ds, lang)
            splits[(ds, lang)] = rows
            have = cached(db, model, ds, lang)
            for qid in sample_ids(rows):
                if qid not in have:
                    work.put((ds, lang, qid))
    todo_total = work.qsize()
    print('%d calls to make, %d available today, %d workers.\n'
          % (todo_total, pool.remaining(), len(keys)))
    if not todo_total:
        return

    state = {'spent': 0, 'done': 0, 'none': 0}
    lock = threading.Lock()
    retired = []
    # A SQLite connection belongs to the thread that made it, so the per-key
    # budgets are read once here and the workers share one writer opened with
    # check_same_thread=False. No worker touches the main connection.
    # Count today's spend from the judgement table, not from key_usage. The
    # judgement rows are written as they happen, so they survive a kill; the
    # key_usage counters are only folded back when a run ends cleanly, and a run
    # that was interrupted would otherwise look to the next one like a key that
    # had never been touched.
    midnight = time.mktime(time.strptime(today(), '%Y-%m-%d'))
    used_by_key = dict(db.execute(
        'SELECT key_fp, COUNT(*) FROM judgement WHERE model=? AND ts>=? '
        'GROUP BY key_fp', (model, midnight)).fetchall())
    for f, s in pool._state().items():          # whichever is larger is safer
        used_by_key[f] = max(used_by_key.get(f, 0), s['calls'])
    writer = sqlite3.connect(DB_PATH, timeout=60, check_same_thread=False)

    def worker(label, key):
        f, last, strikes = fp(key), 0.0, 0
        budget = pool.rpd - used_by_key.get(f, 0)
        while budget > 0:
            try:
                ds, lang, qid = work.get_nowait()
            except queue.Empty:
                return
            gap = 60.0 / q['rpm'] - (time.time() - last)
            if gap > 0:
                time.sleep(gap)
            last = time.time()
            row = splits[(ds, lang)][qid]
            try:
                v = ask_judge(key, model, th, row['query'], row['passage'])
                strikes = 0
            except Throttled:
                # A 429 here is usually the burst of twelve workers starting at
                # once, not an exhausted key: a key that answers eighteen calls
                # back to back a moment later was never out of quota. So back
                # off and try again, and only give up on a key after three in a
                # row. Retiring on the first one costs a twelfth of the
                # throughput for the whole session.
                strikes += 1
                work.put((ds, lang, qid))
                if strikes >= 3:
                    with lock:
                        retired.append((f, label))
                        print('    %s throttled 3x, retiring for today' % label)
                    return
                time.sleep(20 * strikes)
                continue
            except Exception as e:
                # A worker must never die: it is holding a work item, and the
                # queue has already handed it out, so an escaping exception
                # loses that query and a twelfth of the throughput.
                work.put((ds, lang, qid))
                with lock:
                    state['none'] += 1
                    print('    %s error, requeued: %s' % (label, str(e)[:60]))
                time.sleep(2)
                continue
            budget -= 1
            with lock:
                state['spent'] += 1
                if v is None:
                    state['none'] += 1
                else:
                    writer.execute('INSERT OR REPLACE INTO judgement VALUES '
                                   '(?,?,?,?,?,?,?)',
                                   (model, ds, lang, qid, v, f, time.time()))
                    writer.commit()
                    state['done'] += 1
                if state['spent'] % 250 == 0:
                    print('    %d / %d judged' % (state['done'], todo_total))

    threads = [threading.Thread(target=worker, args=(lab, k), daemon=True)
               for lab, k in keys]
    t0 = time.time()
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    writer.close()
    # fold the session's usage back into the shared counters
    for r in db.execute('SELECT key_fp, COUNT(*) FROM judgement WHERE model=? '
                        'GROUP BY key_fp', (model,)).fetchall():
        db.execute('UPDATE key_usage SET calls=? WHERE key_fp=? AND model=? '
                   'AND day=?', (r[1], r[0], model, today()))
    for f, _lab in retired:
        db.execute('UPDATE key_usage SET retired=1 WHERE key_fp=? AND model=? '
                   'AND day=?', (f, model, today()))
    db.commit()

    rate = state['spent'] / max(time.time() - t0, 1) * 60
    print('\n%d calls this session (%.0f per minute), %d unparseable.'
          % (state['spent'], rate, state['none']))
    for ds in datasets:
        for lang in LANGUAGES:
            done = len(cached(db, model, ds, lang))
            want = len(sample_ids(splits[(ds, lang)]))
            print('  %s %-7s %-12s %3d / %d'
                  % ('OK ' if done >= want else '.. ', ds, lang, done, want))
    print('\nPer-key usage today:')
    print(pool.summary())
    if not work.empty():
        print('\n%d calls left unmade: quota. Rerun tomorrow, everything judged '
              'is in the database.' % work.qsize())


def cmd_report(db, model, datasets):
    prof, e2e = [], []
    for ds in datasets:
        for lang in LANGUAGES:
            truth = load_split(ds, lang)
            qids = sample_ids(truth)
            have = cached(db, model, ds, lang)
            j = {q: have[q] for q in qids if q in have}
            if len(j) < 20:
                print('  skip %s/%s: only %d judged' % (ds, lang, len(j)))
                continue

            y = np.array([truth[q]['y'] for q in j])
            yhat = np.array([j[q] for q in j])
            neg, pos = (y == 0), (y == 1)
            fpr = float(yhat[neg].mean()) if neg.any() else np.nan
            fnr = float(1 - yhat[pos].mean()) if pos.any() else np.nan
            prof.append({'dataset': ds, 'language': lang, 'n judged': len(j),
                         'prevalence': float(y.mean()), 'judge FPR': fpr,
                         'judge FNR': fnr,
                         'accuracy': float((yhat == y).mean())})

            if len(j) < max(CAL_SIZES) + 20:
                continue
            jq = sorted(j)
            all_q = sorted(truth)
            rng = np.random.default_rng(SEED)
            for alpha in ALPHAS:
                for n_cal in CAL_SIZES:
                    acc = {'judge': [], 'truth': []}
                    cov = {'judge': [], 'truth': []}
                    for _ in range(N_SPLITS):
                        ids = [jq[i] for i in rng.permutation(len(jq))[:n_cal]]
                        # Evaluate on everything except the queries actually
                        # calibrated on. Excluding the whole judged pool instead
                        # would hand every split the same evaluation set and let
                        # one unlucky pool bias every number; this way the test
                        # set is the population minus a handful, so it is as
                        # representative as the data allows and still disjoint
                        # from the calibration set.
                        drawn = set(ids)
                        ev = [q for q in all_q if q not in drawn]
                        s_eval = np.array([truth[q]['c_q'] for q in ev])
                        y_eval = np.array([truth[q]['y'] for q in ev])
                        s_cal = np.array([truth[q]['c_q'] for q in ids])
                        for arm, lab in (
                                ('judge', np.array([j[q] for q in ids])),
                                ('truth', np.array([truth[q]['y'] for q in ids]))):
                            lam = crc_threshold(s_cal, lab, alpha)
                            ans = s_eval >= lam
                            acc[arm].append(float(np.mean(ans & (y_eval == 0))))
                            cov[arm].append(float(np.mean(ans)))
                    for arm in ('judge', 'truth'):
                        r = np.array(acc[arm])
                        se = float(r.std(ddof=1) / np.sqrt(len(r)))
                        e2e.append({'dataset': ds, 'language': lang,
                                    'alpha': alpha, 'n_cal': n_cal,
                                    'labels': arm, 'mean risk': float(r.mean()),
                                    'MC se': se,
                                    'mean coverage': float(np.mean(cov[arm])),
                                    'breach': float(r.mean()) > alpha + 2 * se})

    if not prof:
        print('Nothing judged yet.')
        return
    os.makedirs(RESULTS, exist_ok=True)
    err = pd.DataFrame(prof)
    for a in ALPHAS:
        err['safe at %.2f' % a] = err['judge FPR'] < a
    err.to_csv(os.path.join(RESULTS, 'judge_error_profile_%s.csv' % model),
               index=False)

    print('\n' + '=' * 74)
    print('  JUDGE ERROR PROFILE  (%s)' % model)
    print('=' * 74)
    print(err.to_string(index=False, float_format=lambda x: '%.4f' % x))
    print('\nFPR is the column that decides it: the rule is that a judge is safe')
    print('for automated labelling only while its FPR stays below alpha.')

    if not e2e:
        print('\nNot enough judged queries yet for the end-to-end test.')
        return
    d = pd.DataFrame(e2e)
    d.to_csv(os.path.join(RESULTS, 'judge_end_to_end_%s.csv' % model),
             index=False)
    print('\n' + '=' * 74)
    print('  CALIBRATED ON JUDGE LABELS vs ON TRUE LABELS')
    print('=' * 74)
    print(d.groupby(['dataset', 'labels', 'alpha'])
          .agg(cells=('breach', 'size'), breaches=('breach', 'sum'),
               mean_risk=('mean risk', 'mean'),
               mean_coverage=('mean coverage', 'mean'))
          .reset_index().to_string(index=False, float_format=lambda x: '%.4f' % x))

    jud = d[d.labels == 'judge'].merge(err[['dataset', 'language', 'judge FPR']],
                                       on=['dataset', 'language'])
    jud['rule says safe'] = jud['judge FPR'] < jud.alpha
    print('\nDoes the rule predict the failures? '
          '(rows: rule, columns: what happened)')
    print(pd.crosstab(jud['rule says safe'], jud['breach']).to_string())
    print('\nSaved to %s' % os.path.relpath(RESULTS, ROOT))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--keys', action='store_true', help='test every key')
    ap.add_argument('--plan', action='store_true', help='quota arithmetic')
    ap.add_argument('--smoke', action='store_true', help='4 calls, verify setup')
    ap.add_argument('--report', action='store_true', help='analyse, no calls')
    ap.add_argument('--model', default=DEFAULT_MODEL)
    ap.add_argument('--datasets', default='tydi', help='comma separated')
    args = ap.parse_args()
    datasets = [d.strip() for d in args.datasets.split(',') if d.strip()]
    model = args.model
    db = connect()

    if args.keys:
        return cmd_keys(model)
    if args.report:
        return cmd_report(db, model, datasets)
    if args.smoke:
        return cmd_smoke(db, model)

    keys = read_keys()
    q = QUOTA.get(model, DEFAULT_QUOTA)
    rpd = int(q['rpd'] * SAFETY_MARGIN)
    want = N_JUDGE * len(LANGUAGES) * len(datasets)
    per_day = rpd * len(keys)
    print('Model    : %s (%d RPM, %d RPD per key)' % (model, q['rpm'], rpd))
    print('Keys     : %d, so %d calls per day' % (len(keys), per_day))
    print('Work     : %d calls for %s' % (want, ', '.join(datasets)))
    print('Sessions : about %d, roughly %.0f min each'
          % (-(-want // max(per_day, 1)),
             min(want, per_day) * (60.0 / q['rpm']) / len(keys) / 60.0))
    print('Database : %s' % os.path.relpath(DB_PATH, ROOT))
    if args.plan:
        return
    print()
    cmd_judge(db, model, datasets)
    cmd_report(db, model, datasets)


if __name__ == '__main__':
    main()
