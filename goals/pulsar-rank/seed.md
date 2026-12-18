Task: write rank.py, a pulsar-candidate ranker for the HTRU2 survey data,
to this contract.

Your program must define exactly one function:

    rank(train_rows, test_rows) -> list[int]

Inputs (the verifier calls rank() in-process with real HTRU2 rows, delivered
IN MEMORY — your file may not read any data file):

- train_rows: 12,528 labeled examples, each a list
  [f1, f2, f3, f4, f5, f6, f7, f8, label] with label 1 = real pulsar,
  0 = radio-frequency interference.
- test_rows: 5,370 candidates, each a list [f1 ... f8], unlabeled.

Features (verified ranges on this box):

    f1 integrated-pulse profile mean   5.8 - 192.6
    f2 integrated-pulse profile std   24.8 -  98.8
    f3 integrated-pulse profile kurt  -1.9 -   8.1
    f4 integrated-pulse profile skew  -1.8 -  68.1
    f5 DM-SNR curve mean               0.2 - 223.4
    f6 DM-SNR curve std                7.4 - 110.6
    f7 DM-SNR curve kurt              -3.1 -  34.5
    f8 DM-SNR curve skew              -2.0 - 1191.0

Return a permutation of 0..5369: every test index exactly once, ordered
most-pulsar-like first. Anything else scores 0.

Scoring: the verifier holds the hidden true labels of the 5,370 test rows
(~9.2% pulsars — a ranker that is lazy scores ~0). SCORE is average
precision of your ordering (step formula) normalized so a random ordering
scores 0.00 and the pass bar — average precision 0.9300 — scores 1.00.
For context: a hand-written engineered logistic baseline reaches 0.9202,
and first attempts from earlier runs landed at 0.91-0.92; the bar sits
above that, so expect to combine and refine models, not just fit one.
Training on train_rows inside rank() is expected; the score is computed
only on the hidden rows, so memorizing training labels gains nothing.

Execution environment — strict, plan for it:

- Python 3.13. You may import ONLY these stdlib modules (both an AST scan
  and a sandboxed __import__ enforce this; anything else, including
  importlib/builtins/os/sys/io/pathlib/subprocess, scores 0):
  math, statistics, random, itertools, functools, collections, operator,
  copy, dataclasses, typing, enum, re, bisect, heapq, array, struct,
  fractions, decimal, json.
- Your code runs with restricted builtins: open/eval/exec/compile are gone.
  File and network access are not possible and not needed.
- Limits: 120 s CPU, 2 GiB RAM per scoring run. Deterministic output on
  identical input (seed any randomness you use).

What the verifier's feedback will teach you each round: the raw average
precision against the reference; the average precision of ranking by each
single raw feature (with its best direction); how many of your top 50 are
real; and feature-mean profiles comparing your top false positives to your
top true positives and to the hidden class means. The features are NOT on
the same scales (f5 spans two orders of magnitude, f8 is heavily skewed):
raw-scale-linear scorers underuse them, and per-feature transforms/scaling
plus a learned weighting is the known path up. You may implement your own
logistic regression / gradient descent / nearest-neighbor / ensemble in
plain Python.

Reply with exactly one fenced block containing the whole rank.py, and
nothing else.
