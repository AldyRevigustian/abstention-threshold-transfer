#!/usr/bin/env python3
"""
calibrate.py - set an abstention threshold for a RAG system, with a
finite-sample risk guarantee, from a small labelled sample of your own traffic.

Companion artifact for "No Free Threshold". Standard library only: no numpy, no
pandas, no install. Python 3.8 or newer.

WHY THIS EXISTS
---------------
If your system can answer "I don't know", it needs a score cutoff. A cutoff
computed on someone else's data does not transfer to yours: in our experiments a
threshold calibrated on one corpus breached its target in 938 of 1980 transfers,
and eleven different label-free repairs all failed to fix it. The only reliable
fix measured was to recalibrate on a small labelled sample of the target itself.
This tool does that arithmetic for you.

WHAT YOU HAVE TO DO BY HAND
---------------------------
One step, and only one: for each sampled query, look at the passage your system
retrieved and say whether it actually answers the question. Roughly 30 seconds
per query, so about 25 minutes for the usual budget.

FOUR COMMANDS
-------------
  plan      how many queries you need to label, for a given error budget
  template  turn your scored queries into a CSV for a human to fill in
  fit       read the filled-in CSV and print the threshold
  monitor   later, check whether that threshold still holds on fresh data

Run any command with --help for its options.
"""

import argparse
import csv
import math
import os
import random
import sys
import time

__version__ = '1.0'

# The loss is bounded by 1 (a query is either answered-and-wrong, or not), which
# is the B in the conformal risk control bound. Do not change it unless you have
# redefined the loss.
LOSS_BOUND = 1.0

# Below this many tolerated errors the threshold is driven by one or two unlucky
# queries and moves a long way if you resample. Four is where the coverage curve
# stops climbing steeply in our measurements.
RECOMMENDED_K = 4

YES = {'1', 'y', 'yes', 'true', 't', 'ya', 'answered', 'answerable'}
NO = {'0', 'n', 'no', 'false', 'f', 'tidak', 'unanswered', 'unanswerable'}


# --------------------------------------------------------------------------
# the arithmetic
# --------------------------------------------------------------------------

def feasibility_floor(alpha, bound=LOSS_BOUND):
    """Smallest labelled sample for which ANY threshold satisfies the guarantee.

    The bound needs (n+1)*alpha - B >= 0. Below this the only admissible action
    is to abstain on everything, which is not a useful system.
    """
    if not 0 < alpha < 1:
        raise ValueError('alpha must be strictly between 0 and 1')
    return int(math.ceil(bound / alpha - 1.0))


def tolerated_errors(n, alpha, bound=LOSS_BOUND):
    """k, the number of labelling errors above the threshold the guarantee
    permits. The threshold ends up just above the (k+1)-th highest-scoring
    unanswerable query, so k is what actually controls how stable it is."""
    return int(math.floor((n + 1) * alpha - bound))


def required_labels(alpha, k=RECOMMENDED_K, bound=LOSS_BOUND):
    """Smallest n whose tolerated-error count reaches k."""
    n = int(math.ceil((k + bound) / alpha - 1.0))
    while tolerated_errors(n, alpha, bound) < k:
        n += 1
    return n


def crc_threshold(scores, labels, alpha, bound=LOSS_BOUND):
    """Conformal risk control threshold.

    Returns the smallest score at which the number of unanswerable queries at or
    above it is within the budget. Returns +inf when no threshold qualifies,
    which means "abstain on everything": either alpha is too strict for this
    sample size, or the scores do not separate at all.

    scores : sequence of floats, one per query (your system's confidence)
    labels : sequence of 0/1, 1 when the retrieved passage really answers it
    """
    pairs = sorted(zip(scores, labels), key=lambda p: p[0])
    n = len(pairs)
    if n == 0:
        raise ValueError('no labelled queries given')
    if alpha >= 1:
        return float('-inf')
    budget = (n + 1) * alpha - bound
    if budget < 0:
        return float('inf')

    # walking down from the top, count unanswerable queries; the threshold is
    # the lowest score whose running count is still within budget
    best = float('inf')
    bad_above = 0
    i = n - 1
    while i >= 0:
        j = i
        # all queries sharing this score enter or leave together
        while j >= 0 and pairs[j][0] == pairs[i][0]:
            if pairs[j][1] == 0:
                bad_above += 1
            j -= 1
        if bad_above <= budget:
            best = pairs[i][0]
        else:
            break
        i = j
    return float(best)


def binom_upper(k, n, delta):
    """Clopper-Pearson upper bound on a rate: the largest p whose LOWER tail
    P(X <= k) is still delta.

    The lower tail is the right one. Solving on the upper tail P(X >= k) finds
    the point below which the observation would be surprising, which is a lower
    confidence limit, and with k = 0 that tail is identically one so the search
    collapses to zero and reports perfect certainty from no evidence at all.

    Bisection rather than a beta quantile, so nothing outside the standard
    library is needed. Returns 1.0 when k == n: having seen only failures, no
    rate below one can be ruled out."""
    if n <= 0 or k >= n:
        return 1.0

    def lower_tail(p):
        return sum(math.comb(n, i) * (p ** i) * ((1 - p) ** (n - i))
                   for i in range(0, k + 1))

    lo, hi = k / float(n), 1.0
    for _ in range(200):
        mid = (lo + hi) / 2
        if lower_tail(mid) > delta:
            lo = mid                # p still too small to be ruled out
        else:
            hi = mid
    return hi


def evaluate(scores, labels, threshold):
    """Coverage and realised risk of a threshold on a labelled set."""
    n = len(scores)
    if n == 0:
        return {'n': 0, 'coverage': 0.0, 'risk': 0.0, 'answered': 0, 'wrong': 0}
    answered = [s >= threshold for s in scores]
    wrong = sum(1 for a, y in zip(answered, labels) if a and y == 0)
    return {'n': n,
            'answered': sum(answered),
            'wrong': wrong,
            'coverage': sum(answered) / n,
            'risk': wrong / n}


# --------------------------------------------------------------------------
# csv plumbing
# --------------------------------------------------------------------------

def parse_label(raw):
    v = str(raw).strip().lower()
    if v in YES:
        return 1
    if v in NO:
        return 0
    return None


def read_labelled(path, score_col, label_col):
    scores, labels, blank, bad = [], [], 0, []
    with open(path, newline='', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            die('%s has no header row' % path)
        for col in (score_col, label_col):
            if col not in reader.fieldnames:
                die('column %r not found in %s. Columns present: %s'
                    % (col, path, ', '.join(reader.fieldnames)))
        for i, row in enumerate(reader, start=2):
            raw = (row.get(label_col) or '').strip()
            if raw == '':
                blank += 1
                continue
            y = parse_label(raw)
            if y is None:
                bad.append((i, raw))
                continue
            try:
                s = float(row[score_col])
            except (TypeError, ValueError):
                bad.append((i, row.get(score_col)))
                continue
            scores.append(s)
            labels.append(y)
    return scores, labels, blank, bad


def die(msg):
    sys.stderr.write('ERROR: %s\n' % msg)
    raise SystemExit(2)


def warn(msg):
    print('  WARNING: %s' % msg)


# --------------------------------------------------------------------------
# commands
# --------------------------------------------------------------------------

def cmd_plan(args):
    alpha = args.alpha
    floor = feasibility_floor(alpha)
    n = required_labels(alpha, args.k)
    print()
    print('  ERROR BUDGET      at most %.0f%% of all queries may be answered wrongly'
          % (100 * alpha))
    print('  LABELS TO COLLECT %d queries' % n)
    print()
    print('  Why that number')
    print('    tolerated errors k        %d   (your choice, %d is the default)'
          % (args.k, RECOMMENDED_K))
    print('    n >= (k+1)/alpha - 1      %d' % n)
    print('    hard floor, n >= 1/a - 1  %d   (below this no threshold is admissible)'
          % floor)
    print()
    print('  Effort  about %d minutes for one person at 30 seconds per query.'
          % max(1, int(round(n * 0.5))))
    print()
    print('  Other budgets for reference')
    print('    %-8s %-8s %-8s' % ('alpha', 'floor', 'k=%d' % args.k))
    for a in (0.01, 0.02, 0.05, 0.10, 0.20):
        print('    %-8.2f %-8d %-8d' % (a, feasibility_floor(a),
                                        required_labels(a, args.k)))
    print()
    print('  Next: run "template" to produce the sheet a human fills in.')
    print()


def cmd_template(args):
    rows = []
    with open(args.scores, newline='', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            die('%s has no header row' % args.scores)
        for col in (args.score_col, args.query_col):
            if col not in reader.fieldnames:
                die('column %r not found. Columns present: %s'
                    % (col, ', '.join(reader.fieldnames)))
        for row in reader:
            try:
                float(row[args.score_col])
            except (TypeError, ValueError):
                continue
            rows.append(row)

    if not rows:
        die('no rows with a usable score in %s' % args.scores)

    n = args.n if args.n else required_labels(args.alpha, args.k)
    if len(rows) < n:
        warn('only %d scored queries available, %d requested. Using all of them.'
             % (len(rows), n))
        warn('with %d labels your tolerated-error count is k = %d'
             % (len(rows), tolerated_errors(len(rows), args.alpha)))
        n = len(rows)

    rng = random.Random(args.seed)
    sample = rng.sample(rows, n)

    passage_col = args.passage_col if args.passage_col in (rows[0].keys()) else None
    out_cols = [args.query_col] + ([passage_col] if passage_col else []) \
        + [args.score_col, 'answers_question']
    with open(args.out, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(out_cols)
        for r in sample:
            w.writerow([r.get(c, '') for c in out_cols[:-1]] + [''])

    print()
    print('  Wrote %s with %d rows.' % (args.out, n))
    print()
    print('  Now, for each row, fill in the LAST column:')
    print('    yes  the retrieved passage really does answer the question')
    print('    no   it does not, even if it looks related')
    print()
    print('  Judge only what is in front of you. Do not go and look the answer up')
    print('  elsewhere: the question is whether THIS passage answers it.')
    if not passage_col:
        warn('no passage column found, so the sheet has only the query text.')
        warn('add the retrieved passage with --passage-col so the judge can see it.')
    print()
    print('  Then: calibrate.py fit --labels %s --alpha %.2f' % (args.out, args.alpha))
    print()


JUDGE_PROMPT = """You are grading a retrieval system.

Question:
%s

Retrieved passage:
%s

Does this passage contain the answer to the question?

Rules:
- Judge only the passage shown. Do not use outside knowledge.
- Being on the same topic is not enough. The passage must answer the question.
- If you are unsure, answer no.

Reply with exactly one word: yes or no."""

# Which thinking setting a model answers under differs between model families,
# and the wrong one returns an empty response rather than an error: reasoning
# tokens come out of the same output budget as the answer, so the model thinks
# until nothing is left. The options are tried in order and the first that
# answers a known question correctly is kept.
THINKING_OPTIONS = [{'thinkingLevel': 'minimal'}, {'thinkingLevel': 'low'},
                    None, {'thinkingLevel': 'medium'}]
_THINKING = {}


def _gemini(key, model, text, thinking):
    import json
    import urllib.error
    import urllib.request
    cfg = {'temperature': 0.0, 'maxOutputTokens': 8}
    if thinking:
        cfg['thinkingConfig'] = thinking
    body = json.dumps({'contents': [{'parts': [{'text': text}]}],
                       'generationConfig': cfg}).encode('utf-8')
    url = ('https://generativelanguage.googleapis.com/v1beta/models/'
           '%s:generateContent?key=%s' % (model, key))
    req = urllib.request.Request(url, data=body,
                                 headers={'Content-Type': 'application/json'})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            out = json.loads(r.read())
    except urllib.error.HTTPError as e:
        raise RuntimeError('HTTP %d: %s'
                           % (e.code, e.read().decode('utf-8', 'ignore')[:200]))
    cand = (out.get('candidates') or [{}])[0]
    parts = (cand.get('content') or {}).get('parts') or []
    t = ''.join(p.get('text', '') for p in parts).strip().lower()
    return 1 if t.startswith('yes') else (0 if t.startswith('no') else None)


def ask_judge(key, model, query, passage):
    if model not in _THINKING:
        probe = JUDGE_PROMPT % ('What is the capital of France?',
                                'Paris is the capital of France.')
        for cfg in THINKING_OPTIONS:
            try:
                if _gemini(key, model, probe, cfg) == 1:
                    _THINKING[model] = cfg
                    break
            except RuntimeError:
                continue
        else:
            die('%s did not answer a trivial probe under any thinking setting.'
                % model)
    for attempt in range(4):
        try:
            return _gemini(key, model, JUDGE_PROMPT % (query, passage[:1500]),
                           _THINKING[model])
        except Exception:
            time.sleep(2 ** attempt)
    return None


def cmd_judge(args):
    key = os.environ.get(args.key_env)
    if not key:
        die('%s is not set. Export your API key, or label by hand with '
            '"template".' % args.key_env)

    rows = []
    with open(args.scores, newline='', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            die('%s has no header row' % args.scores)
        for col in (args.score_col, args.query_col, args.passage_col):
            if col not in reader.fieldnames:
                die('column %r not found. Columns present: %s'
                    % (col, ', '.join(reader.fieldnames)))
        for row in reader:
            try:
                float(row[args.score_col])
            except (TypeError, ValueError):
                continue
            rows.append(row)
    if not rows:
        die('no rows with a usable score in %s' % args.scores)

    n = args.n if args.n else required_labels(args.alpha, args.k)
    if len(rows) < n:
        warn('only %d scored queries available, %d requested.' % (len(rows), n))
        n = len(rows)
    rng = random.Random(args.seed)
    sample = rng.sample(rows, n)

    check = min(args.check, n)
    to_check = set(rng.sample(range(n), check))

    print()
    print('  Judging %d queries with %s.' % (n, args.model))
    verdicts = []
    for i, r in enumerate(sample):
        v = ask_judge(key, args.model, r[args.query_col], r[args.passage_col])
        verdicts.append(v)
        if (i + 1) % 10 == 0:
            print('    %d / %d' % (i + 1, n))
        time.sleep(args.pause)

    unusable = sum(1 for v in verdicts if v is None)
    cols = [args.query_col, args.passage_col, args.score_col,
            'judge_says', 'answers_question']
    with open(args.out, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(cols)
        for i, r in enumerate(sample):
            v = verdicts[i]
            w.writerow([r.get(args.query_col, ''), r.get(args.passage_col, ''),
                        r.get(args.score_col, ''),
                        '' if v is None else ('yes' if v else 'no'),
                        'CHECK' if i in to_check else ''])

    print()
    print('  Wrote %s.' % args.out)
    if unusable:
        warn('%d queries came back unreadable and have a blank judge column.'
             % unusable)
    print()
    print('  The judge has NOT been trusted yet, and must not be. Its labels are')
    print('  only safe while its false-positive rate stays under alpha, and that')
    print('  rate cannot be known without checking some of them by hand.')
    print()
    print('  So: %d rows are marked CHECK in the answers_question column.' % check)
    print('  Replace each CHECK with yes or no, judging the passage yourself and')
    print('  ignoring what the judge column says. Leave every other row alone.')
    print()
    print('  Then: calibrate.py audit --labels %s --alpha %.2f'
          % (args.out, args.alpha))
    print()


def cmd_audit(args):
    rows = []
    with open(args.labels, newline='', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            die('%s has no header row' % args.labels)
        for col in ('judge_says', args.label_col):
            if col not in reader.fieldnames:
                die('column %r not found. Run "judge" to produce this file.' % col)
        rows = list(reader)

    pairs, pending = [], 0
    for r in rows:
        human = parse_label(r.get(args.label_col, ''))
        judge = parse_label(r.get('judge_says', ''))
        if (r.get(args.label_col, '') or '').strip().upper() == 'CHECK':
            pending += 1
        elif human is not None and judge is not None:
            pairs.append((judge, human))

    if pending:
        die('%d rows still say CHECK. Replace each with yes or no first.'
            % pending)
    if not pairs:
        die('no row has both a judge verdict and a human label. Nothing to audit.')

    neg = [(j, h) for j, h in pairs if h == 0]
    pos = [(j, h) for j, h in pairs if h == 1]
    fp = sum(1 for j, _ in neg if j == 1)
    fn = sum(1 for j, _ in pos if j == 0)
    fpr = fp / float(len(neg)) if neg else float('nan')
    hi = binom_upper(fp, len(neg), args.delta) if neg else 1.0

    print()
    print('  AUDIT of the judge, against %d queries you checked yourself'
          % len(pairs))
    print()
    print('    you said NO  (unanswerable)   %d' % len(neg))
    print('      judge said yes anyway       %d   <- these are what matter' % fp)
    print('    you said YES (answerable)     %d' % len(pos))
    print('      judge said no anyway        %d' % fn)
    print()
    if neg:
        print('    judge false-positive rate     %.1f%%' % (100 * fpr))
        print('    upper bound on that rate      %.1f%%  (%.0f%% confidence)'
              % (100 * hi, 100 * (1 - args.delta)))
    print('    target alpha                  %.1f%%' % (100 * args.alpha))
    print()

    if not neg:
        die('none of your checked queries was unanswerable, so the judge\'s '
            'false-positive rate is unmeasured. Check more rows.')

    if hi <= args.alpha:
        out = args.out or args.labels.replace('.csv', '_filled.csv')
        with open(args.labels, newline='', encoding='utf-8-sig') as f:
            src = list(csv.DictReader(f))
            cols = list(src[0].keys())
        with open(out, 'w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            for r in src:
                if not (r.get(args.label_col, '') or '').strip():
                    r[args.label_col] = r.get('judge_says', '')
                w.writerow(r)
        print('  VERDICT  safe. Even the upper bound on the judge\'s')
        print('           false-positive rate is inside the budget.')
        print()
        print('  Wrote %s with the judge\'s labels filled in.' % out)
        print('  Then: calibrate.py fit --labels %s --alpha %.2f'
              % (out, args.alpha))
    elif fpr <= args.alpha:
        print('  VERDICT  inconclusive. The rate you measured is inside the budget')
        print('           but the upper bound is not, which on this few checks is')
        print('           usually just the sample size. Check more rows and rerun.')
    else:
        print('  VERDICT  DO NOT AUTOMATE at this alpha. The judge calls')
        print('           unanswerable queries answerable too often, which removes')
        print('           them from the error budget, lowers the threshold and')
        print('           raises the real risk, silently.')
        print()
        print('  Label the remaining rows by hand, or raise alpha if your')
        print('  application genuinely tolerates the larger budget.')
    print()


def cmd_fit(args):
    scores, labels, blank, bad = read_labelled(args.labels, args.score_col,
                                               args.label_col)
    print()
    print('  READ %s' % args.labels)
    print('    usable rows       %d' % len(scores))
    if blank:
        print('    blank labels      %d  (skipped)' % blank)
    if bad:
        print('    unreadable rows   %d  (skipped, first at line %d: %r)'
              % (len(bad), bad[0][0], bad[0][1]))
    if not scores:
        die('no usable labelled rows. Fill in the answers_question column.')

    n = len(scores)
    n_pos = sum(labels)
    n_neg = n - n_pos
    alpha = args.alpha
    floor = feasibility_floor(alpha)
    k = tolerated_errors(n, alpha)

    print('    answerable        %d' % n_pos)
    print('    unanswerable      %d' % n_neg)
    print()

    stop = False
    if n_neg == 0:
        warn('every sampled query is answerable. The threshold cannot be placed:')
        warn('there are no wrong answers to control. Sample harder queries.')
        stop = True
    if n_pos == 0:
        warn('no sampled query is answerable. Either the sample is wrong or the')
        warn('retrieval is failing outright. Fix retrieval before calibrating.')
        stop = True
    if n < floor:
        warn('%d labels is below the hard floor of %d for alpha = %.2f.'
             % (n, floor, alpha))
        warn('No threshold can satisfy the guarantee. Label more, or raise alpha.')
        stop = True
    if stop:
        print()
        raise SystemExit(1)

    lam = crc_threshold(scores, labels, alpha)
    res = evaluate(scores, labels, lam)

    print('  GUARANTEE')
    print('    target risk alpha      %.3f' % alpha)
    print('    tolerated errors k     %d' % k)
    if k < RECOMMENDED_K:
        warn('k = %d is low. The threshold rests on %d unlucky queries and will'
             % (k, k + 1))
        warn('move noticeably if you resample. Consider %d labels (k = %d).'
             % (required_labels(alpha, RECOMMENDED_K), RECOMMENDED_K))
    print()

    if lam == float('inf'):
        print('  RESULT  abstain on everything.')
        print()
        warn('No threshold meets the target on this sample. Either the scores do')
        warn('not separate answerable from unanswerable queries at all, or alpha')
        warn('is too strict for %d labels. Check the score column first.' % n)
        print()
        raise SystemExit(1)

    print('  THRESHOLD  %.6f' % lam)
    print()
    print('  On the labelled sample')
    print('    answered            %d of %d  (coverage %.1f%%)'
          % (res['answered'], res['n'], 100 * res['coverage']))
    print('    answered wrongly    %d of %d  (risk %.1f%%)'
          % (res['wrong'], res['n'], 100 * res['risk']))
    print()
    print('  Use it as: answer when score >= %.6f, otherwise abstain.' % lam)
    print()
    print('  Read the coverage and risk above as a description of THIS sample,')
    print('  not as a test of the guarantee. The guarantee is over the random')
    print('  draw of the calibration set, so a single sample cannot confirm it.')
    print('  Run "monitor" on fresh labelled data to check it in the field.')
    print()

    if args.out:
        with open(args.out, 'w', encoding='utf-8') as f:
            f.write('# produced by calibrate.py %s\n' % __version__)
            f.write('threshold=%.10f\n' % lam)
            f.write('alpha=%.4f\n' % alpha)
            f.write('n_labels=%d\n' % n)
            f.write('tolerated_errors=%d\n' % k)
            f.write('sample_coverage=%.6f\n' % res['coverage'])
            f.write('sample_risk=%.6f\n' % res['risk'])
        print('  Saved %s' % args.out)
        print()


def cmd_monitor(args):
    scores, labels, blank, bad = read_labelled(args.labels, args.score_col,
                                               args.label_col)
    if not scores:
        die('no usable labelled rows in %s' % args.labels)
    res = evaluate(scores, labels, args.threshold)
    alpha = args.alpha
    n = res['n']
    hi = binom_upper(res['wrong'], n, args.delta)

    print()
    print('  MONITOR  threshold %.6f against alpha %.3f' % (args.threshold, alpha))
    print()
    print('    fresh labelled queries   %d' % n)
    print('    answered                 %d  (coverage %.1f%%)'
          % (res['answered'], 100 * res['coverage']))
    print('    answered wrongly         %d  (risk %.1f%%)'
          % (res['wrong'], 100 * res['risk']))
    print('    upper bound on risk      %.1f%%  (%.0f%% confidence)'
          % (100 * hi, 100 * (1 - args.delta)))
    print()
    if hi <= alpha:
        print('  VERDICT  holds. Even the upper bound is within budget.')
    elif res['risk'] <= alpha:
        print('  VERDICT  inconclusive. The point estimate is within budget but the')
        print('           upper bound is not. Label more queries before deciding.')
    else:
        print('  VERDICT  BREACHED. The observed risk exceeds the target.')
        print('           Recalibrate: run "fit" on this fresh sample.')
    print()
    print('  Rerun this whenever the document collection changes materially, the')
    print('  mix of questions shifts, or the model is swapped or upgraded.')
    print()


# --------------------------------------------------------------------------

def main(argv=None):
    p = argparse.ArgumentParser(
        prog='calibrate.py',
        description='Set an abstention threshold with a finite-sample risk guarantee.',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='By hand:\n'
               '  calibrate.py plan --alpha 0.10\n'
               '  calibrate.py template --scores scored.csv --alpha 0.10\n'
               '  ...you fill in the answers_question column...\n'
               '  calibrate.py fit --labels to_label.csv --alpha 0.10\n'
               '\n'
               'With an LLM doing most of the labelling:\n'
               '  calibrate.py judge --scores scored.csv --alpha 0.10 --check 20\n'
               '  ...you fill in only the 20 rows marked CHECK...\n'
               '  calibrate.py audit --labels to_label.csv --alpha 0.10\n'
               '  calibrate.py fit --labels to_label_filled.csv --alpha 0.10\n'
               '\n'
               'The audit step is not optional. A judge is only safe while its\n'
               'false-positive rate is under alpha, and that rate cannot be known\n'
               'without checking some of its answers yourself.\n')
    p.add_argument('--version', action='version', version='calibrate.py ' + __version__)
    sub = p.add_subparsers(dest='cmd')

    a = sub.add_parser('plan', help='how many queries you need to label')
    a.add_argument('--alpha', type=float, required=True,
                   help='error budget, e.g. 0.10 for at most 10 percent wrong')
    a.add_argument('--k', type=int, default=RECOMMENDED_K,
                   help='tolerated errors, default %d' % RECOMMENDED_K)
    a.set_defaults(func=cmd_plan)

    b = sub.add_parser('template', help='make the sheet a human fills in')
    b.add_argument('--scores', required=True, help='CSV of scored queries')
    b.add_argument('--alpha', type=float, required=True)
    b.add_argument('--k', type=int, default=RECOMMENDED_K)
    b.add_argument('--n', type=int, default=None, help='override the sample size')
    b.add_argument('--out', default='to_label.csv')
    b.add_argument('--score-col', default='score')
    b.add_argument('--query-col', default='query')
    b.add_argument('--passage-col', default='passage')
    b.add_argument('--seed', type=int, default=0)
    b.set_defaults(func=cmd_template)

    c = sub.add_parser('fit', help='compute the threshold from filled-in labels')
    c.add_argument('--labels', required=True)
    c.add_argument('--alpha', type=float, required=True)
    c.add_argument('--score-col', default='score')
    c.add_argument('--label-col', default='answers_question')
    c.add_argument('--out', default=None, help='write the threshold to this file')
    c.set_defaults(func=cmd_fit)

    e = sub.add_parser('judge', help='let an LLM pre-label, with a check sample')
    e.add_argument('--scores', required=True, help='CSV of scored queries')
    e.add_argument('--alpha', type=float, required=True)
    e.add_argument('--k', type=int, default=RECOMMENDED_K)
    e.add_argument('--n', type=int, default=None, help='override the sample size')
    e.add_argument('--check', type=int, default=20,
                   help='rows you will verify by hand, default 20')
    e.add_argument('--model', default='gemini-3.5-flash-lite')
    e.add_argument('--key-env', default='GEMINI_API_KEY')
    e.add_argument('--pause', type=float, default=0.0,
                   help='seconds between calls, raise if rate limited')
    e.add_argument('--out', default='to_label.csv')
    e.add_argument('--score-col', default='score')
    e.add_argument('--query-col', default='query')
    e.add_argument('--passage-col', default='passage')
    e.add_argument('--seed', type=int, default=0)
    e.set_defaults(func=cmd_judge)

    g = sub.add_parser('audit', help='measure the judge before trusting it')
    g.add_argument('--labels', required=True)
    g.add_argument('--alpha', type=float, required=True)
    g.add_argument('--delta', type=float, default=0.05,
                   help='1 - confidence for the upper bound, default 0.05')
    g.add_argument('--label-col', default='answers_question')
    g.add_argument('--out', default=None, help='where to write the filled sheet')
    g.set_defaults(func=cmd_audit)

    d = sub.add_parser('monitor', help='check a live threshold on fresh labels')
    d.add_argument('--labels', required=True)
    d.add_argument('--alpha', type=float, required=True)
    d.add_argument('--threshold', type=float, required=True)
    d.add_argument('--delta', type=float, default=0.05,
                   help='1 - confidence for the upper bound, default 0.05')
    d.add_argument('--score-col', default='score')
    d.add_argument('--label-col', default='answers_question')
    d.set_defaults(func=cmd_monitor)

    args = p.parse_args(argv)
    if not getattr(args, 'cmd', None):
        p.print_help()
        return 0
    args.func(args)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
