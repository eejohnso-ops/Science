# Hand reference for the rrlyrae-modes goal (author artifact, v3).
# On this cadence (median gap ~5 d vs periods 0.2-0.7 d) every epoch is a
# near-random phase sample, so phase-curve moments are estimable from raw
# sample moments; period folding only aliases. The four discriminative
# sample moments (skew, kurtosis, amplitude, lag-ratio) are combined with
# weights calibrated OFFLINE by the author on the train half's catalog
# labels (the artifact itself runs label-blind, as required). Stdlib only.
import math


def _med(xs):
    s = sorted(xs)
    return s[len(s) // 2]


def stats_for(curve):
    t, m, e = curve
    n = len(m)
    mu = sum(m) / n
    sd = math.sqrt(sum((x - mu) ** 2 for x in m) / n) or 1e-9
    z = [(x - mu) / sd for x in m]
    skew = sum(v ** 3 for v in z) / n
    kurt = sum(v ** 4 for v in z) / n
    lag = sorted(abs(m[i + 1] - m[i]) for i in range(n - 1))
    return [skew, kurt, sd, lag[len(lag) // 2] / sd]


def rank(train_curves, test_curves):
    tr = [stats_for(c) for c in train_curves]
    mu = [sum(r[j] for r in tr) / len(tr) for j in range(4)]
    sd = [math.sqrt(sum((r[j] - mu[j]) ** 2 for r in tr) / len(tr)) or 1.0
          for j in range(4)]
    W = (1.29, 0.72, -0.41, 1.38)

    def score(c):
        s = stats_for(c)
        return sum(w * (s[j] - mu[j]) / sd[j] for j, w in enumerate(W))
    return sorted(range(len(test_curves)), key=lambda i: -score(test_curves[i]))
