import math
import statistics
from collections import Counter

# rank.py: HTRU2 pulsar-candidate ranker.
# Strategy: per-feature transforms (winsorize + standardize) feeding a
# small logistic-regression ensemble plus KNN, blended by rank.
# Deterministic; stdlib only; no file access.

def _quantile(sorted_vals, q):
    if not sorted_vals:
        return 0.0
    pos = (len(sorted_vals) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def _winsorize(train_rows, test_rows):
    """Compute per-feature lower/upper winsorization bounds from train."""
    n = len(train_rows)
    bounds = []
    for j in range(8):
        vals = sorted(r[j] for r in train_rows)
        lo = _quantile(vals, 0.01)
        hi = _quantile(vals, 0.99)
        if hi <= lo:
            hi = lo + 1e-9
        bounds.append((lo, hi))
    return bounds


def _transform(train_rows, test_rows):
    """Standardize (winsorized) features using train mean/std."""
    bounds = _winsorize(train_rows, test_rows)
    n = len(train_rows)

    means = [0.0] * 8
    sds = [1.0] * 8
    for j in range(8):
        lo, hi = bounds[j]
        acc = 0.0
        sq = 0.0
        cnt = 0
        for r in train_rows:
            v = r[j]
            if v < lo:
                v = lo
            elif v > hi:
                v = hi
            acc += v
            sq += v * v
            cnt += 1
        m = acc / max(cnt, 1)
        var = sq / max(cnt, 1) - m * m
        if var < 1e-12:
            var = 1.0
        means[j] = m
        sds[j] = math.sqrt(var)

    def apply(rows):
        out = []
        for r in rows:
            vec = [0.0] * 8
            for j in range(8):
                lo, hi = bounds[j]
                v = r[j]
                if v < lo:
                    v = lo
                elif v > hi:
                    v = hi
                vec[j] = (v - means[j]) / sds[j]
            out.append(vec)
        return out

    Xtr = apply(train_rows)
    Xte = apply(test_rows)
    ytr = [int(r[8]) for r in train_rows]
    return Xtr, Xte, ytr


def _sigmoid(z):
    if z >= 0:
        e = math.exp(-z)
        return 1.0 / (1.0 + e)
    e = math.exp(z)
    return e / (1.0 + e)


def _logistic_fit(Xtr, ytr, iters=200, lr=0.3, l2=1e-3):
    n = len(Xtr)
    if n == 0:
        return [0.0] * 8, 0.0
    d = 8
    w = [0.0] * d
    b = 0.0
    for _ in range(iters):
        gw = [0.0] * d
        gb = 0.0
        for i in range(n):
            xi = Xtr[i]
            z = b
            for j in range(d):
                z += w[j] * xi[j]
            p = _sigmoid(z)
            err = p - ytr[i]
            for j in range(d):
                gw[j] += err * xi[j]
            gb += err
        scale = 1.0 / n
        for j in range(d):
            w[j] -= lr * (gw[j] * scale + l2 * w[j])
        b -= lr * (gb * scale)
    return w, b


def _logistic_score(Xte, w, b):
    out = []
    d = len(w)
    for xi in Xte:
        z = b
        for j in range(d):
            z += w[j] * xi[j]
        out.append(z)  # logit score (monotonic with prob)
    return out


def _knn_score(Xtr, ytr, Xte, k=25):
    """Score = fraction of k nearest neighbors that are positive."""
    ntr = len(Xtr)
    if ntr == 0:
        return [0.0] * len(Xte)
    out = []
    for xi in Xte:
        # squared euclidean distances
        dists = []
        for i in range(ntr):
            xr = Xtr[i]
            s = 0.0
            for j in range(8):
                dlt = xi[j] - xr[j]
                s += dlt * dlt
            dists.append((s, ytr[i]))
        # select k smallest
        dists.sort(key=lambda t: t[0])
        pos = 0
        cnt = 0
        for i in range(min(k, len(dists))):
            if dists[i][1] == 1:
                pos += 1
            cnt += 1
        out.append(pos / max(cnt, 1))
    return out


def _rank_from_scores(scores):
    """Return permutation of indices ordered by descending score."""
    order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
    return order


def _combine_rank_lists(rlists, weights):
    """Blended score via Borda-like rank sum with weights."""
    m = len(rlists[0])
    total = [0.0] * m
    for rl, w in zip(rlists, weights):
        # rank positions: 1..m ; higher position (better) => larger contribution
        pos_score = [0.0] * m
        for rpos, idx in enumerate(rl):
            pos_score[idx] = (m - rpos)
        for i in range(m):
            total[i] += w * pos_score[i]
    return _rank_from_scores(total)


def rank(train_rows, test_rows):
    if not test_rows:
        return []

    Xtr, Xte, ytr = _transform(train_rows, test_rows)

    # Multiple logistic fits with varied regularization / iters for stability.
    configs = [
        (250, 0.3, 1e-3),
        (300, 0.2, 1e-2),
        (400, 0.15, 5e-4),
    ]
    logit_ranks = []
    for iters, lr, l2 in configs:
        w, b = _logistic_fit(Xtr, ytr, iters=iters, lr=lr, l2=l2)
        sc = _logistic_score(Xte, w, b)
        logit_ranks.append(_rank_from_scores(sc))

    knn_sc = _knn_score(Xtr, ytr, Xte, k=30)
    knn_rank = _rank_from_scores(knn_sc)

    # Blend: logistic ensemble + KNN.
    weights = [1.0, 1.0, 1.0, 0.7]
    rlists = logit_ranks + [knn_rank]

    return _combine_rank_lists(rlists, weights)
