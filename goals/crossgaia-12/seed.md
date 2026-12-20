Task: write rank.py, a pulsation-mode discriminator for real RR Lyrae
light curves from the Gaia survey, to this contract.

Your program must define exactly one function:

    rank(train_curves, test_curves) -> list[int]

Inputs (the verifier calls rank() in-process with real light curves,
delivered IN MEMORY - your file may not read any data file):

- train_curves: 1,239 real Gaia DR1 epoch G light curves.
- test_curves: 1,239 more real curves, same survey pool.

Each curve is a list [times, mags, errs] of float lists, equal length
(25-230 points): times = days since the curve's first epoch (ascending),
mags = Gaia G magnitudes (lower is brighter), errs = formal photometric
errors.

The background: every curve is a real RR Lyrae star (period 0.2-0.7 d).
Each is pulsating in one of two modes - the FUNDAMENTAL mode (RRab,
asymmetric sawtooth light curve, larger amplitude) or the FIRST OVERTONE
(RRc, nearly sinusoidal, smaller amplitude). The labels come from an
independent Gaia data release's variability pipeline, NOT shown to you.

Return a permutation of 0..1238: every test index exactly once, ordered
most-first-overtone (RRc)-like first. Anything else scores 0.

Scoring: SCORE is the average precision of your ordering against the
hidden mode labels (RRc), normalized so a random ordering scores 0.00 and
the pass bar - average precision 0.9500 - scores 1.00. RRc are ~25% of the
pool, so a lazy ordering scores ~0. For context: single statistics ranked
by themselves land well below the bar (no named one is enough), a
hand-built blend of light-curve shape statistics reaches 0.9102, and a
previously evolved detector - one that combined distribution moments with
a bounded period grid - reaches 0.9437 on this exact grading. The bar
sits above the best solution that exists, so you must improve on what is
known: better noise handling, better shape estimators, or better learned
combinations than any published attempt.

A sampling note that matters: the median gap between observations is ~5
days but the periods are 0.2-0.7 days, so naive period-folding aliases
badly - on this cadence the observations are close to random phase draws
of the light curve, which is why the DISTRIBUTION of magnitudes carries
the mode's shape.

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

The train curves are unlabeled: this is a ranking/discrimination task, not
supervised learning. What the verifier's feedback will teach you each
round: the raw average precision against the pass bar and reference; the
average precision of ranking by each of several single naive statistics
(std, lag-mad, kurtosis) in each direction; how many of your top 50 are
really RRc; and profile means [n_epochs, span_days, std_mag, skew,
lag-mad, kurtosis] comparing your top false positives to your top correct
hits and to the hidden RRc/RRab class means.

Reply with exactly one fenced block containing the whole rank.py, and
nothing else.
