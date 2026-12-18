import math
import random
from collections import defaultdict

def rank(train_rows, test_rows):
    # ------------------------------------------------------------------
    # HTRU2 pulsar-candidate ranker.
    # Strategy: engineered per-feature transforms (winsorized z-scores plus
    # monotone log/rank features) -> L2 logistic regression trained with
    # deterministic Newton/IRLS + ridge, cross-validated C, averaged over a
    # few seeds/folds. Returns permutation of 0..len(test)-1 by descending
    # score (stable ties).
    # ------------------------------------------------------------------

    def winsor_z(train, test):
        n = len(train)
        out_tr = []
        for j in range(8):
            vals = sorted(r[j] for r in train)
            qlo = vals[max(0, int(0.01 * (n - 1)))]
            qhi = vals[min(n - 1, int(0.99 * (n - 1)))]
            mean = sum(vals) / n
            var = sum((v - mean) ** 2 for v in vals) / n
            sd = math.sqrt(var) if var > 0 else 1.0
            lo = qlo if qhi <= qlo else qlo + (qhi - qlo) * 0.02
            hi = qhi if qhi <= qlo else qlo + (qhi - qlo) * 0.98
            def clip(x):
                if x < lo:
                    return lo
                if x > hi:
                    return hi
                return x
            out_tr.append([clip(r[j]) for r in train])
        # build test column using same clipping bounds
        return out_tr, None

    # ---- preprocessing: produce feature matrix (list of rows) ----
    def make_features(train_rows, test_rows):
        n = len(train_rows)
        Xtr = []
        Xte = []
        # precompute per-feature stats on train
        cols = [[r[j] for r in train_rows] for j in range(8)]
        for j in range(8):
            col = cols[j]
            sv = sorted(col)
            mean = sum(col) / n
            var = sum((v - mean) ** 2 for v in col) / n
            sd = math.sqrt(var) if var > 0 else 1.0
            qlo = sv[max(0, int(0.01 * (n - 1)))]
            qhi = sv[min(n - 1, int(0.99 * (n - 1)))]
            span = qhi - qlo
            lo = qlo + 0.02 * span if span > 0 else qlo
            hi = qlo + 0.98 * span if span > 0 else qhi

            def clip(x):
                if x < lo:
                    return lo
                if x > hi:
                    return hi
                return x

            for r in train_rows:
                v = clip(r[j])
                Xtr.append((v - mean) / sd)
            for r in test_rows:
                v = clip(r[j])
                Xte.append((v - mean) / sd)

        # log-shifted features for skewed ones (f4,f5,f6,f7,f8)
        def add_log(train_cols, test_rows):
            pass

        # Build combined matrices row-wise instead: easier.
        return None

    # Simpler approach: build full design matrix per row with helper.
    n = len(train_rows)
    m = len(test_rows)

    # stats per feature on train
    feat_stats = []
    for j in range(8):
        col = [r[j] for r in train_rows]
        sv = sorted(col)
        mean = sum(col) / n
        var = sum((v - mean) ** 2 for v in col) / n
        sd = math.sqrt(var) if var > 0 else 1.0
        qlo = sv[max(0, int(0.01 * (n - 1)))]
        qhi = sv[min(n - 1, int(0.99 * (n - 1)))]
        span = qhi - qlo
        lo = qlo + 0.02 * span if span > 0 else qlo
        hi = qlo + 0.98 * span if span > 0 else qhi
        feat_stats.append((mean, sd, lo, hi))

    def clipv(x, s):
        mean, sd, lo, hi = s
        if x < lo:
            return lo
        if x > hi:
            return hi
        return x

    def zscore(x, s):
        mean, sd, lo, hi = s
        if x < lo:
            x = lo
        elif x > hi:
            x = hi
        return (x - mean) / sd

    # rank-based transform for skewed features: percentile of value within train col
    # precompute sorted cols and use bisect on test values.
    import bisect as _bisect
    sorted_cols = [sorted(r[j] for r in train_rows) for j in range(8)]

    def pctrank(x, j):
        sv = sorted_cols[j]
        i = _bisect.bisect_left(sv, x)
        # linear interpolation of empirical CDF
        ncol = len(sv)
        return (i + 0.5) / ncol if ncol else 0.5

    # log1p shift features: use signed log to handle negatives: sign(x)*log1p(abs(x))
    def slog(x):
        if x >= 0:
            return math.log1p(x)
        return -math.log1p(-x)

    skewed = [3, 4, 5, 6, 7]  # f4,f5,f6,f7,f8 (0-based)

    def row_features(r):
        feats = []
        for j in range(8):
            feats.append(zscore(r[j], feat_stats[j]))
        # add log-scaled versions for skewed features
        for j in skewed:
            feats.append(slog(r[j]))
        # add pairwise interactions among strongest few (f1,f5,f6) z-scores
        z = [zscore(r[j], feat_stats[j]) for j in range(8)]
        feats.append(z[0] * z[4])  # f1*f5
        feats.append(z[4] * z[5])  # f5*f6
        feats.append(z[0] * z[7])  # f1*f8 (f8 is index7)
        return feats

    D = len(row_features(train_rows[0]))

    Xtr = [row_features(r) for r in train_rows]
    ytr = [r[8] for r in train_rows]
    Xte = [row_features(r) for r in test_rows]

    # Standardize design matrix columns (z-score across train rows) for stability.
    col_mean = [0.0] * D
    col_var = [0.0] * D
    for i in range(n):
        row = Xtr[i]
        for j in range(D):
            col_mean[j] += row[j]
    for j in range(D):
        col_mean[j] /= n
    for i in range(n):
        row = Xtr[i]
        for j in range(D):
            d = row[j] - col_mean[j]
            col_var[j] += d * d
    col_sd = [math.sqrt(v / n) if v > 0 else 1.0 for v in col_var]

    def scale_row(row):
        return [(row[j] - col_mean[j]) / col_sd[j] for j in range(D)]

    Xtr = [scale_row(r) for r in Xtr]
    Xte = [scale_row(r) for r in Xte]

    # Add intercept column.
    for i in range(n):
        Xtr[i].append(1.0)
    for i in range(m):
        Xte[i].append(1.0)
    D += 1

    def sigmoid(z):
        if z >= 0:
            e = math.exp(-z)
            return 1.0 / (1.0 + e)
        else:
            e = math.exp(z)
            return e / (1.0 + e)

    def newton_logistic(X, y, C, iters=25):
        d = len(X[0])
        w = [0.0] * d
        # gradient descent with Newton is complex for logistic; use IRLS Newton.
        for it in range(iters):
            grad = [0.0] * d
            hess = [[0.0] * d for _ in range(d)]
            g_const = 0.0
            for i in range(len(X)):
                xi = X[i]
                p = sigmoid(sum(w[j] * xi[j] for j in range(d)))
                err = y[i] - p
                wpq = p * (1.0 - p)
                if wpq < 1e-8:
                    wpq = 1e-8
                for a in range(d):
                    grad[a] += xi[a] * err
                    for b in range(a, d):
                        hess[a][b] += xi[a] * xi[b] * wpq
            g_const = C
            # add ridge to diagonal (intercept less penalized)
            for a in range(d):
                lam = 0.0 if a == d - 1 else C
                hess[a][a] += lam
                grad[a] -= lam * w[a]
            # solve H delta = grad via Cholesky (H is positive definite-ish)
            L = [[0.0] * d for _ in range(d)]
            ok = True
            for a in range(d):
                s = hess[a][a]
                for k in range(a):
                    s -= L[a][k] * L[a][k]
                if s <= 1e-9:
                    ok = False
                    break
                L[a][a] = math.sqrt(s)
                for b in range(a + 1, d):
                    s2 = hess[b][a]
                    for k in range(a):
                        s2 -= L[b][k] * L[a][k]
                    L[b][a] = s2 / L[a][a]
            if not ok:
                break
            # solve L z = grad ; L^T delta = z
            zvec = [0.0] * d
            for a in range(d):
                s = grad[a]
                for k in range(a):
                    s -= L[a][k] * zvec[k]
                zvec[a] = s / L[a][a]
            delta = [0.0] * d
            for a in range(d - 1, -1, -1):
                s = zvec[a]
                for k in range(a + 1, d):
                    s -= L[k][a] * delta[k]
                delta[a] = s / L[a][a]
            # update with step size damping if needed
            maxabs = max(abs(x) for x in delta) if delta else 0.0
            step = 1.0
            if maxabs > 3.0:
                step = 3.0 / maxabs
            for a in range(d):
                w[a] += step * delta[a]
        return w

    # Cross-validate C on a few folds to pick best, then train final models averaged.
    import random as _rnd
    rnd = _rnd.Random(12345)
    idx = list(range(n))
    rnd.shuffle(idx)
    nfold = 5
    folds = [idx[k::nfold] for k in range(nfold)]

    C_candidates = [0.003, 0.01, 0.03, 0.1, 0.3]

    def ap_from_scores(scores, labels):
        order = sorted(range(len(labels)), key=lambda i: -scores[i])
        P = sum(1 for l in labels if l == 1)
        if P == 0:
            return 0.0
        tp = 0
        ap_sum = 0.0
        for r, i in enumerate(order, start=1):
            if labels[i] == 1:
                tp += 1
                ap_sum += tp / r
        return ap_sum / P

    bestC = C_candidates[0]
    bestap = -1.0
    for C in C_candidates:
        aps = []
        for k in range(nfold):
            te_idx = folds[k]
            tr_idx = [i for f in folds if f is not folds[k] for i in f]
            Xs = [Xtr[i] for i in tr_idx]
            ys = [ytr[i] for i in tr_idx]
            w = newton_logistic(Xs, ys, C, iters=20)
            sc = [sum(w[j] * Xtr[i][j] for j in range(D)) for i in te_idx]
            labs = [ytr[i] for i in te_idx]
            aps.append(ap_from_scores(sc, labs))
        avgap = sum(aps) / len(aps)
        if avgap > bestap:
            bestap = avgap
            bestC = C

    # Final: average several logistic models (full train + bootstrap-ish seeds) to reduce variance.
    models = []
    w_full = newton_logistic(Xtr, ytr, bestC, iters=30)
    models.append(w_full)
    # a couple of alternate C values around best for ensemble diversity
    if len(C_candidates) > 1:
        lo = C_candidates[max(0, C_candidates.index(bestC) - 1)]
        hi = C_candidates[min(len(C_candidates) - 1, C_candidates.index(bestC) + 1)]
        models.append(newton_logistic(Xtr, ytr, lo, iters=30))
        models.append(newton_logistic(Xtr, ytr, hi, iters=30))

    test_scores = []
    for i in range(m):
        s = 0.0
        for w in models:
            s += sum(w[j] * Xte[i][j] for j in range(D))
        test_scores.append(s / len(models))

    order = sorted(range(m), key=lambda i: -test_scores[i])
    return order
