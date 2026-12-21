Task: write rank.py, a light-curve shape discriminator for a pool of
synthetic RR Lyrae-shaped pulsating stars, to this contract.

Your program must define exactly one function:

    rank(train_curves, test_curves) -> list[int]

Inputs (the verifier calls rank() in-process, delivered IN MEMORY - your
file may not read any data file):

- train_curves: 320 synthetic epoch G light curves.
- test_curves: 80 more synthetic curves from the same generator.

Each curve is a list [times, mags, errs] of float lists, equal length
(25-300 points): times = days since the curve's first epoch (ascending),
mags = G magnitudes (lower is brighter), errs = per-point photometric
error estimates.

The background: every curve is a pulsator with period in 0.30-0.55 days,
sampled on a survey-like cadence of 1-3 days over ~300 days. Each belongs
to one of two shape families, labelled 0 and 1. ONE family is strongly
non-sinusoidal (harmonic-rich, with LARGE per-curve variation in how
harmonic-rich it is); the other is nearly sinusoidal. Which label carries
which shape is NOT disclosed to you - discover it from feedback. What IS
disclosed, and matters: the two families were generated with IDENTICAL
period distributions - period ordering carries no class information
(measured: ranking by the fitted period scores 0.5718 against a random
ordering's 0.5548). Amplitude carries none either. Two more disclosed
facts you should plan around: the harmonic-rich family's harmonic content
varies so much from star to star that its distribution genuinely OVERLAPS
the sinusoidal family's - no single threshold separates them; and the
errs column is a conservative estimate that tends to OVERSTATE the true
per-point scatter, so noise corrections built on errs over-correct.

Return a permutation of 0..79: every test index exactly once, ordered
most-class-1-like first. Anything else scores 0.

Scoring: SCORE is the average precision of your ordering against the
hidden class labels, normalized so a random ordering scores ~0.00 and the
pass bar - raw average precision 0.9000 - scores 1.00. Class 1 is ~47.5%
of the test pool. Measured anchors on this exact grading: ranking by the
fitted period 0.5718; the solution reproduced below 0.751394. You are
NOT starting from scratch: that best-so-far artifact (raw AP 0.751394)
is reproduced in full below. Your task is to IMPROVE on it.

A sampling note that matters: the median gap between observations is ~2
days but the periods are 0.30-0.55 days, so naive period folding aliases
badly - and the period peaks on a 300-day baseline are NARROW, so any
period search needs a fine grid (a grid step of ~0.003 d mislocks onto
aliases roughly a quarter of the time). The DISTRIBUTION of magnitudes,
and harmonic fits at correctly locked periods, carry the shape.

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

The train curves are unlabeled: this is a discrimination task, not
supervised learning. Each scored round the verifier returns the raw
average precision, so you can tell a wrong-signed shape feature from a
weak one.

Best solution so far (raw AP 0.751394, md5 1f240f736a305d338cfeefd6ff659d99):

```python
import math


def _fit(x, y):
    best = (-1.0, 0.0)
    for k in range(200):
        p = 0.29 + 0.28 * k / 199
        c = sum(yi * math.cos(2 * math.pi * xi / p) for xi, yi in zip(x, y))
        s = sum(yi * math.sin(2 * math.pi * xi / p) for xi, yi in zip(x, y))
        pw = c * c + s * s
        if pw > best[0]:
            best = (pw, p)
    f = 1.0 / best[1]
    n = len(y)
    mu = sum(y) / n
    amps = []
    for k in (1, 2, 3):
        c = sum((yi - mu) * math.cos(2 * math.pi * f * k * xi)
                for xi, yi in zip(x, y)) * 2 / n
        s = sum((yi - mu) * math.sin(2 * math.pi * f * k * xi)
                for xi, yi in zip(x, y)) * 2 / n
        amps.append(math.hypot(c, s))
    return amps


def rank(train_curves, test_curves):
    stats = []
    for x, y, e in test_curves:
        a = _fit(x, y)
        stats.append(math.sqrt(a[1] * a[1] + a[2] * a[2]))
    return sorted(range(len(test_curves)), key=lambda i: -stats[i])
```
