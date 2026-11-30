# calibrate.py

Set an abstention threshold for a RAG system, with a finite-sample risk
guarantee, from a small labelled sample of your own traffic.

Companion artifact for *The Price of Transferring an Abstention Threshold
Across Languages*.

Standard library only. No numpy, no pandas, no install. Python 3.8+.

## When you need this

You need it if your system can say "I don't know", which means somewhere in your
code there is a score cutoff. You do **not** need it if your pipeline always
answers with the top-k passages.

The cutoff is the problem. A cutoff computed on someone else's data does not
transfer to yours. In our experiments a threshold calibrated in one language
failed its guarantee in 731 of 1980 transfers to another, and none of seven
label-free corrections was shown to beat simply rescaling the risk level by a
constant.
The only reliable fix we measured was to recalibrate on a small labelled sample
of the target itself.

**Do not copy a threshold out of this paper, a tutorial, or a library default.**
Compute your own. That is the entire point.

## What you have to do by hand

One step. For each sampled query, look at the passage your system retrieved and
say whether it actually answers the question. About 30 seconds each, so roughly
25 minutes for the usual budget. Everything else is arithmetic and this tool
does it.

## Quick start

```bash
# 1. how many queries must a human label?
python calibrate.py plan --alpha 0.10

# 2. draw the sample and produce a sheet to fill in
python calibrate.py template --scores scored.csv --alpha 0.10

# 3. ...a human fills in the answers_question column of to_label.csv...

# 4. compute the threshold
python calibrate.py fit --labels to_label.csv --alpha 0.10 --out threshold.txt

# 5. months later, check it still holds on fresh labelled data
python calibrate.py monitor --labels fresh.csv --alpha 0.10 --threshold 0.61
```

## Letting an LLM do most of the labelling

Steps 2 and 3 can be handed to a model, but only under a check. A judge's labels
are safe exactly while its **false-positive rate** stays under your alpha, and
that rate cannot be known without verifying some of its answers yourself. So the
tool will call a judge and then refuse to use its labels until you have.

```bash
export GEMINI_API_KEY=...

# judge all 49, and mark 20 of them for you to verify
python calibrate.py judge --scores scored.csv --alpha 0.10 --check 20

# ...you fill in only the 20 rows marked CHECK, ignoring the judge column...

# measure the judge against your 20, then decide
python calibrate.py audit --labels to_label.csv --alpha 0.10

# if it passed, the sheet comes back filled in
python calibrate.py fit --labels to_label_filled.csv --alpha 0.10
```

`audit` reports a Clopper-Pearson upper bound on the judge's false-positive rate,
not the point estimate, and only clears the judge when even that bound is inside
your budget. Expect it to say *inconclusive* when you have checked very few
queries: twenty checks with no false positive still admit a true rate near 14
percent, which is not good enough for an alpha of 0.10. That is the tool working,
not failing. Check more rows, or label the whole sample by hand.

The direction matters more than the accuracy. A judge that wrongly says
"unanswerable" only costs you coverage. A judge that wrongly says "answerable"
removes a query from the error budget, lowers the threshold, and raises the real
risk with nothing in the output to show for it.

## The input file

`scored.csv` is whatever your pipeline can already produce. One row per query:

| column | meaning |
|---|---|
| `query` | the question text |
| `passage` | the top passage your retriever returned |
| `score` | your reranker's confidence for that query |

Use `--score-col`, `--query-col` and `--passage-col` if your headers differ.

For the score, use **one number per query**. If your reranker scores several
candidate passages, take the maximum: if the best candidate is weak, the rest are
weaker.

## How to judge a row

The only question is: **does this passage answer this question?**

- Judge only what is in front of you. Do not go and look the answer up elsewhere.
- Topically related is not the same as answering. A passage about health
  insurance in general does not answer a question about dental cover.
- When genuinely unsure, mark it **no**. Erring toward "no" costs you a little
  coverage. Erring toward "yes" quietly breaks the guarantee.

Accepted values: `yes`/`no`, `1`/`0`, `true`/`false`, `ya`/`tidak`.

## How many labels

Set by the number of calibration errors the guarantee tolerates,
`k = floor((n+1) * alpha - 1)`, not by the sample size directly. We use
`k = 4`, a choice rather than a derived optimum, so:

| target error rate | labels needed | hard floor |
|---|---|---|
| 20% | 24 | 4 |
| 10% | 49 | 9 |
| 5% | 99 | 19 |
| 2% | 249 | 49 |

Below the hard floor no threshold satisfies the guarantee at all and the tool
refuses rather than returning something meaningless.

## Reading the output of `fit`

The coverage and risk printed on the labelled sample **describe that sample**.
They are not a test of the guarantee, which is over the random draw of the
calibration set and cannot be confirmed from a single draw. Use `monitor` on
fresh data for a field check.

## When to rerun

The same failure happens over time, not only across languages. Recalibrate when

- the document collection changes materially
- the mix of questions users ask shifts
- the reranker or embedding model is swapped or upgraded
- you launch in a new language or a new domain

## Limits worth knowing

- The score must be **one number per query**. Systems that need several passages
  combined to answer a question break this assumption.
- The guarantee covers "the retrieved passage supports an answer". It does not
  cover whether the generated text is faithful to that passage. That is a
  separate check.
- If your judge is an automated one rather than a human, its errors must lean
  toward marking queries unanswerable. A judge that leans the other way inflates
  coverage while silently breaking the target.

## Files

| file | what it is |
|---|---|
| `calibrate.py` | the tool, single file, standard library only |
| `example_scored.csv` | nine rows, the worked example from the paper |

Verified against the reference implementation used for every number in the
paper: identical thresholds on 4000 randomised cases, including tied scores.
