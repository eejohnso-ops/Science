Task: write rank.py, a planted-anomaly detector for real Gaia survey light
curves, to this contract.

Your program must define exactly one function:

    rank(train_curves, test_curves) -> list[int]

Inputs (the verifier calls rank() in-process with real light curves,
delivered IN MEMORY - your file may not read any data file):

- train_curves: 1,587 CLEAN light curves (no planted events). They are real
  Gaia DR1 epoch photometry of variable-star candidates, and each shows its
  own natural variability.
- test_curves: 1,587 curves from the same survey pool. EXACTLY HALF have one
  synthetic anomaly planted by the verifier; the kind, time, width and
  strength are hidden from you, and so are the labels.

Each curve is a list [times, mags, errs] of float lists, equal length
(25-230 points): times = days since the curve's first epoch (ascending),
mags = Gaia G magnitudes (lower is brighter), errs = formal photometric
errors (roughly 0.01-0.1 mag).

The planted anomaly is one of four shapes (chosen per curve, parameters
random within a range):

- flare: fast rise then exponential decay brightening,
- transit: one box-shaped dimming lasting less than about 2 days,
- eclipses: repeated box-shaped dimmings with period 2-12 days,
- step: a permanent brightening jump (outburst onset).

Return a permutation of 0..1586: every test index exactly once, ordered
most-anomalous-looking first. Anything else scores 0.

Scoring: SCORE is the average precision of your ordering against the hidden
planted labels, normalized so a random ordering scores 0.00 and the pass
bar - average precision 0.7000 - scores 1.00. For context: a hand-written
statistical detector reaches 0.6865, and naive single-statistic rankings
(max deviation, scatter, range, skewness) land at 0.43-0.62 - no single
shape-free statistic is enough; these stars are genuinely variable, with
natural wander much larger than the formal photometric errors (the errs you
are given are optimistic). The train_curves are your free sample of what
natural variability looks like - what a planted curve looks like RELATIVE
to that background is the signal.

Execution environment - strict, plan for it:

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
precision against the pass bar and reference; the average precision of
ranking by each single naive statistic (best direction); how many of your
top 50 are actually planted; and profile means [n_epochs, span_days,
median-absolute-deviation, median formal err, max deviation in err units]
comparing your top false positives to your top hits and to the hidden
planted/clean class means.

Reply with exactly one fenced block containing the whole rank.py, and
nothing else.
