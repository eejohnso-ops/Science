# Hand reference for the planted-anomaly goal (author artifact, v3).
# Core insight: on a variable-star background, the planted event shows up
# as EXCESS variability relative to what the curve's own character predicts
# (range) plus a shape asymmetry term (skew, which the flares drive). Both
# statistics are residualized against a linear null model fit on the CLEAN
# train curves, then combined. Stdlib only.
import math


def _lstsq(X, y, lam=1e-6):
    d = len(X[0])
    A = [[sum(x[j] * x[k] for x in X) + (lam if j == k else 0.0)
          for k in range(d)] for j in range(d)]
    b = [sum(x[j] * yi for x, yi in zip(X, y)) for j in range(d)]
    for i in range(d):
        p = max(range(i, d), key=lambda r: abs(A[r][i]))
        A[i], A[p] = A[p], A[i]
        b[i], b[p] = b[p], b[i]
        piv = A[i][i] or 1e-9
        for r in range(d):
            if r == i:
                continue
            f = A[r][i] / piv
            for k in range(i, d):
                A[r][k] -= f * A[i][k]
            b[r] -= f * b[i]
    return [b[j] / (A[j][j] or 1e-9) for j in range(d)]


def _feats(curve):
    t, m, e = curve
    n = len(m)
    dif = sorted(abs(m[i + 1] - m[i]) for i in range(n - 1))
    sl = dif[len(dif) // 2] / 0.6745 / math.sqrt(2.0) if dif else 1e-3
    span = t[-1] - t[0]
    return [1.0, n, span, sl, _mad(e), _mad(m), n * span / 100.0]


def _mad(xs):
    s = sorted(xs)
    return s[len(s) // 2]


def _range(curve):
    m = curve[1]
    return max(m) - min(m)


def _skew(curve):
    m = curve[1]
    mu = sum(m) / len(m)
    sd = math.sqrt(sum((x - mu) ** 2 for x in m) / len(m)) or 1e-9
    return sum((x - mu) ** 3 for x in m) / len(m) / sd ** 3


def rank(train_curves, test_curves):
    Xtr = [_feats(c) for c in train_curves]
    fits = []
    for fn in (_range, _skew):
        ys = [fn(c) for c in train_curves]
        w = _lstsq(Xtr, ys)
        res = [y - sum(a * b for a, b in zip(w, x)) for x, y in zip(Xtr, ys)]
        sd = math.sqrt(sum(res[j] ** 2 for j in range(len(res))) / len(res)) or 1.0
        fits.append((w, sd))
    Xte = [_feats(c) for c in test_curves]

    def score(i):
        s = 0.0
        for si, fn in enumerate((_range, _skew)):
            w, sd = fits[si]
            pred = sum(a * b for a, b in zip(w, Xte[i]))
            s += (fn(test_curves[i]) - pred) / sd
        return s
    return sorted(range(len(test_curves)), key=lambda i: -score(i))
