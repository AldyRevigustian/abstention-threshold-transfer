"""How many TyDi QA validation queries appear in Mr. TyDi train?

Matches question text exactly and after light normalization. Mr. TyDi test is
drawn from TyDi QA dev, so it serves as a positive control. Also counts the
MIRACL queries that match a TyDi QA query.

Run:  python results_extra/b4_mrtydi_overlap.py
"""
import io
import os
import pickle
import unicodedata

import pandas as pd

import common

OUT = common.OUT
TOPICS = os.path.join(OUT, 'external', 'mrtydi_topics')


def exact(t):
    return ' '.join(str(t).split())


def loose(t):
    t = unicodedata.normalize('NFKC', str(t)).casefold()
    return ''.join(ch for ch in t if not (unicodedata.category(ch)[0] in 'PZ' or ch.isspace()))


def topics(lang, split):
    out = []
    for line in io.open(os.path.join(TOPICS, '%s.topics.%s.txt' % (lang, split)), encoding='utf-8'):
        parts = line.rstrip('\n').split('\t', 1)
        if len(parts) == 2:
            out.append(parts[1])
    return out


def main():
    rows = []
    for lang in common.LANGUAGES:
        tq = [v['query'] for v in common.load_split('tydi', lang).values()]
        mq = [e['query'] for g in ('answerable', 'unanswerable') for e in pickle.load(open(
            os.path.join(common.CANDIDATES, 'abstention_split_miracl_%s.pkl' % lang), 'rb'))[g]]
        row = {'language': lang, 'tydi queries': len(tq), 'miracl queries': len(mq)}
        for split in ('train', 'dev', 'test'):
            tp = topics(lang, split)
            row['mrtydi %s topics' % split] = len(tp)
            for name, f in (('exact', exact), ('loose', loose)):
                s = {f(x) for x in tp}
                row['tydi in mrtydi %s (%s)' % (split, name)] = sum(f(q) in s for q in tq)
        for name, f in (('exact', exact), ('loose', loose)):
            s = {f(x) for x in tq}
            row['miracl in tydi (%s)' % name] = sum(f(q) in s for q in mq)
        rows.append(row)
    d = pd.DataFrame(rows)
    tot = d.drop(columns='language').sum()
    tot['language'] = 'all'
    d = pd.concat([d, pd.DataFrame([tot])], ignore_index=True)
    d.to_csv(os.path.join(OUT, 'b4_mrtydi_overlap.csv'), index=False)
    pd.set_option('display.width', 250)
    print(d.T.to_string())


if __name__ == '__main__':
    main()
