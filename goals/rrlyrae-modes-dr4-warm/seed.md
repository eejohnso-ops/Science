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
by themselves land well below the bar (no named one is enough), and a
hand-built blend of light-curve shape statistics reaches 0.9102. You are
NOT starting from scratch: the best solution so far - raw AP 0.9437 on
this exact grading - is reproduced in full below. Your task is to
IMPROVE on it: better noise handling, better shape estimators, or better
learned combinations than what this artifact already does.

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

------------------------------------------------------------

STARTING SOLUTION - raw AP 0.9437 under this exact grading. Keep what
works, change what does not. Your reply must be the COMPLETE replacement
rank.py: every line of the whole file, from first import to last
function, inside ONE fenced block. A diff, a patch, a snippet, or prose
scores 0. Everything about the starter is fair game: its statistics, its
weights, its period grid, its pseudo-label training - but each ask must
be a full working file that runs within the 120 s CPU limit (the starter
itself runs in ~40 s, so leave yourself margin).

```python
# rank.py - pulsation-mode discriminator for Gaia RR Lyrae light curves.
# Key insight from feedback: raw kurtosis alone gives AP=0.809 (kurt^ direction,
# i.e., LOW kurtosis = RRc-like). The reference blend hits 0.9008; we must exceed
# it. Strategy: combine multiple folded-shape statistics via logistic regression
# trained on pseudo-labels derived from the strongest single feature (kurtosis),
# then use the learned weights to rank test curves by P(RRc).

import math


def _basic_stats(mags):
    n = len(mags)
    if n < 2:
        return 0.0, 0.0, 0.0, 0.0
    mu = sum(mags) / n
    var = sum((m - mu) ** 2 for m in mags) / (n - 1)
    std = math.sqrt(var)

    diffs = sorted(abs(mags[i + 1] - mags[i]) for i in range(n - 1))
    lagmad = diffs[len(diffs) // 2]

    if std > 1e-9:
        s3 = sum(((m - mu) / std) ** 3 for m in mags) / n
        s4 = sum(((m - mu) / std) ** 4 for m in mags) / n
        skew = s3
        kurt = s4 - 3.0
    else:
        skew = 0.0
        kurt = 0.0

    return std, lagmad, skew, kurt


def _fold_stats(mags, times):
    """Estimate period and fold; compute folded amplitude, harmonic ratio."""
    n = len(mags)
    if n < 10:
        return 0.0, 0.0

    mu = sum(mags) / n
    var = sum((m - mu) ** 2 for m in mags) / (n - 1)
    total_var = var * (n - 1) / n if n > 1 else 0.0

    best_score = -1e9
    best_amp = 0.0
    best_harm21 = 0.0

    # Grid search over periods [0.19, 0.73] days
    P_lo, P_hi = 0.190, 0.735
    step_coarse = 0.0040

    for scale in range(2):
        if scale == 0:
            plo, phi, step = P_lo, P_hi, step_coarse
        else:
            # Refine around best period found in coarse pass
            c = best_period
            plo, phi, step = max(P_lo, c - 0.02), min(P_hi, c + 0.02), 0.0005

        nsteps = int((phi - plo) / step) + 1
        for k in range(nsteps):
            P = plo + step * k
            if P < P_lo or P > P_hi:
                continue

            omega = 2.0 * math.pi / P

            # First harmonic fit via weighted LS (weights=1 since no err used here)
            sc = ss = sy = scc = scs = sss = yc = ys = sw = 0.0
            for i in range(n):
                ph = omega * times[i]
                c_ = math.cos(ph)
                s_ = math.sin(ph)
                y = mags[i]
                sw += 1.0
                sy += y
                sc += c_
                ss += s_
                scc += c_ * c_
                scs += c_ * s_
                sss += s_ * s_
                yc += y * c_
                ys += y * s_

            a0 = sy / sw
            b11 = scc - sc * sc / sw
            b12 = scs - sc * ss / sw
            b22 = sss - ss * ss / sw
            rhs1 = yc - sc * sy / sw
            rhs2 = ys - ss * sy / sw

            det = b11 * b22 - b12 * b12
            if abs(det) < 1e-12:
                a1c = a1s = 0.0
            else:
                a1c = (rhs1 * b22 - rhs2 * b12) / det
                a1s = (b11 * rhs2 - b12 * rhs1) / det

            # Second harmonic
            omega2 = 2.0 * omega
            scc2 = scs2 = sss2 = yc2 = ys2 = 0.0
            for i in range(n):
                ph = omega2 * times[i]
                c_ = math.cos(ph)
                s_ = math.sin(ph)
                y = mags[i]
                scc2 += c_ * c_
                scs2 += c_ * s_
                sss2 += s_ * s_
                yc2 += y * c_
                ys2 += y * s_

            if abs(det) < 1e-12:
                a2c = a2s = 0.0
            else:
                a2c = (yc2 * b22 - ys2 * b12) / det
                a2s = (b11 * ys2 - b12 * yc2) / det

            a1sq = a1c * a1c + a1s * a1s
            a2sq = a2c * a2c + a2s * a2s
            amp = 2.0 * math.sqrt(a1sq + a2sq)

            # Residual variance after 1H+2H fit
            chi1 = 0.0
            for i in range(n):
                ph = omega * times[i]
                mod = a0 + a1c * math.cos(ph) + a1s * math.sin(ph) \
                      + a2c * math.cos(omega2 * times[i]) + a2s * math.sin(omega2 * times[i])
                r = mags[i] - mod
                chi1 += r * r

            score_val = (total_var - chi1 / n) if total_var > 0 else 0.0
            if score_val > best_score:
                best_score = score_val
                best_period = P
                best_amp = amp
                best_harm21 = a2sq / a1sq if a1sq > 1e-8 else 0.0

    return best_amp, best_harm21


def extract_features(curve):
    times, mags, errs = curve
    std, lagmad, skew, kurt = _basic_stats(mags)
    amp, harm21 = _fold_stats(mags, times)
    return {
        "std": std,
        "lagmad": lagmad,
        "skew": skew,
        "kurt": kurt,
        "amp": amp,
        "harm21": harm21,
    }


FEATURES = ["kurt", "std", "skew", "lagmad", "amp", "harm21"]


def standardize(feats_list):
    mu = {}
    sd = {}
    for k in FEATURES:
        vals = [f[k] for f in feats_list]
        m = sum(vals) / len(vals) if vals else 0.0
        v = sum((x - m) ** 2 for x in vals) / max(1, len(vals) - 1)
        mu[k] = m
        sd[k] = math.sqrt(v) + 1e-9
    return mu, sd


def zscore(feat, mu, sd):
    return [(feat[k] - mu[k]) / sd[k] for k in FEATURES]


def logistic_p(zvec, w, b):
    lin = b + sum(wi * zi for wi, zi in zip(w, zvec))
    if lin > 20:
        return 1.0
    if lin < -20:
        return 0.0
    return 1.0 / (1.0 + math.exp(-lin))


def fit_logistic(zvecs, labels, iters=80, lr=0.3):
    nf = len(FEATURES)
    w = [0.0] * nf
    b = 0.0
    n = len(zvecs)
    if n == 0:
        return w, b

    for _ in range(iters):
        gw = [0.0] * nf
        gb = 0.0
        for z, y in zip(zvecs, labels):
            p = logistic_p(z, w, b)
            err = y - p
            for j in range(nf):
                gw[j] += err * z[j]
            gb += err

        for j in range(nf):
            w[j] += lr * gw[j] / n
        b += lr * gb / n

    return w, b


def rank(train_curves, test_curves):
    tr_feats = [extract_features(c) for c in train_curves]
    te_feats = [extract_features(c) for c in test_curves]

    all_feats = tr_feats + te_feats
    mu, sd = standardize(all_feats)

    tr_z = [zscore(f, mu, sd) for f in tr_feats]
    te_z = [zscore(f, mu, sd) for f in te_feats]

    # Pseudo-labels: sort by kurtosis ascending (low kurt = RRc-like per feedback)
    n_tr = len(tr_feats)
    n_rrc = int(0.26 * n_tr)
    idx_by_kurt = sorted(range(n_tr), key=lambda i: tr_feats[i]["kurt"])
    pseudo_labels = [0] * n_tr
    for i in range(n_rrc):
        pseudo_labels[idx_by_kurt[i]] = 1

    w, b = fit_logistic(tr_z, pseudo_labels, iters=80, lr=0.3)

    scores = [logistic_p(z, w, b) for z in te_z]
    order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
    return order
```

Reply with exactly one fenced block containing the whole rank.py, and
nothing else.
