import math


def rank(train_rows, test_rows):
    # ------------------------------------------------------------------
    # HTRU2 pulsar-candidate ranker (pure stdlib).
    # Strategy: engineered feature transforms (winsorized z-scores + log1p
    # variants for skewed features), L2 logistic regression trained with
    # Newton/IRLS and ridge, hyperparameter C chosen by 5-fold CV on AP.
    # Ensemble of a few C values; stable tie-breaking by index.
    # ------------------------------------------------------------------

    n = len(train_rows)
    m = len(test_rows)

    # ---- per-feature statistics on training data ---------------------
    stats = []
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
        stats.append((mean, sd, lo, hi))

    def zscore(x, j):
        mean, sd, lo, hi = stats[j]
        if x < lo:
            x = lo
        elif x > hi:
            x = hi
        return (x - mean) / sd

    # log-shift for skewed features (f4..f8 => indices 3..7)
    def slog(x):
        if x >= 0:
            return math.log1p(x)
        return -math.log1p(-x)

    skewed_idx = [3, 4, 5, 6, 7]

    # ---- design matrix builder --------------------------------------
    base_feats = 8
    extra_feats = len(skewed_idx) + 3  # logs + interactions
    D = base_feats + extra_feats

    def row_features(r):
        f = [0.0] * D
        for j in range(8):
            f[j] = zscore(r[j], j)
        k = 8
        for j in skewed_idx:
            f[k] = slog(r[j])
            k += 1
        # interactions among strongest signals (z-scores)
        f[base_feats + len(skewed_idx)] = zscore(r[0], 0) * zscore(r[4], 4)   # IP mean x DM mean
        f[base_feats + len(skewed_idx) + 1] = zscore(r[4], 4) * zscore(r[5], 5)  # DM mean x DM std
        f[base_feats + len(skewed_idx) + 2] = zscore(r[0], 0) * zscore(r[7], 7)  # IP mean x DM skew
        return f

    Xtr = [row_features(r) for r in train_rows]
    ytr = [r[8] for r in train_rows]
    Xte = [row_features(r) for r in test_rows]

    # ---- standardize design columns (across train rows) --------------
    col_mean = [0.0] * D
    for i in range(n):
        row = Xtr[i]
        for j in range(D):
            col_mean[j] += row[j]
    for j in range(D):
        col_mean[j] /= n

    col_sd = [0.0] * D
    for i in range(n):
        row = Xtr[i]
        for j in range(D):
            d = row[j] - col_mean[j]
            col_sd[j] += d * d
    for j in range(D):
        v = col_sd[j] / n
        col_sd[j] = math.sqrt(v) if v > 0 else 1.0

    def scale_row(row):
        return [(row[j] - col_mean[j]) / col_sd[j] for j in range(D)]

    Xtr = [scale_row(r) for r in Xtr]
    Xte = [scale_row(r) for r in Xte]

    # add intercept column at the end
    D += 1
    for i in range(n):
        Xtr[i].append(1.0)
    for i in range(m):
        Xte[i].append(1.0)

    # ---- logistic regression via Newton/IRLS with ridge -------------
    def sigmoid(z):
        if z >= 0:
            e = math.exp(-z)
            return 1.0 / (1.0 + e)
        else:
            e = math.exp(z)
            return e / (1.0 + e)

    def solve_spd(H, g):
        """Solve H x = g for symmetric positive-definite H via Cholesky."""
        d = len(g)
        L = [[0.0] * d for _ in range(d)]
        for a in range(d):
            s = H[a][a]
            for k in range(a):
                s -= L[a][k] * L[a][k]
            if s <= 1e-9:
                return None
            L[a][a] = math.sqrt(s)
            for b in range(a + 1, d):
                s2 = H[b][a]
                for k in range(a):
                    s2 -= L[b][k] * L[a][k]
                L[b][a] = s2 / L[a][a]
        # forward solve L z = g
        z = [0.0] * d
        for a in range(d):
            s = g[a]
            for k in range(a):
                s -= L[a][k] * z[k]
            z[a] = s / L[a][a]
        # back solve L^T x = z
        x = [0.0] * d
        for a in range(d - 1, -1, -1):
            s = z[a]
            for k in range(a + 1, d):
                s -= L[k][a] * x[k]
            x[a] = s / L[a][a]
        return x

    def newton_logistic(X, y, C, iters=30):
        d = len(X[0])
        w = [0.0] * d
        for _ in range(iters):
            grad = [0.0] * d
            H = [[0.0] * d for _ in range(d)]
            for i in range(len(X)):
                xi = X[i]
                z = 0.0
                for j in range(d):
                    z += w[j] * xi[j]
                p = sigmoid(z)
                err = y[i] - p
                wpq = p * (1.0 - p)
                if wpq < 1e-7:
                    wpq = 1e-7
                for a in range(d):
                    grad[a] += xi[a] * err
                    xa = xi[a]
                    for b in range(a, d):
                        H[a][b] += xa * xi[b] * wpq
            # ridge: penalize all but intercept (last)
            for a in range(d - 1):
                grad[a] -= C * w[a]
                H[a][a] += C
            # solve H delta = grad
            delta = solve_spd(H, grad)
            if delta is None:
                break
            maxabs = 0.0
            for x in delta:
                ax = abs(x)
                if ax > maxabs:
                    maxabs = ax
            step = 1.0
            if maxabs > 3.0:
                step = 3.0 / maxabs
            for a in range(d):
                w[a] += step * delta[a]
        return w

    # ---- average precision scorer -----------------------------------
    def ap_from_scores(scores, labels):
        order = sorted(range(len(labels)), key=lambda i: (-scores[i], i))
        P = 0
        for l in labels:
            if l == 1:
                P += 1
        if P == 0:
            return 0.0
        tp = 0
        ap_sum = 0.0
        for r, i in enumerate(order, start=1):
            if labels[i] == 1:
                tp += 1
                ap_sum += tp / r
        return ap_sum / P

    # ---- cross-validate C -------------------------------------------
    idx = list(range(n))
    # deterministic shuffle (no random module needed for reproducibility)
    def det_shuffle(lst, seed=987654321):
        # simple LCG-based deterministic shuffle using only stdlib-safe math
        x = seed & 0xFFFFFFFF
        a = 1103515245
        c = 12345
        mod = (1 << 32)
        res = list(lst)
        n_ = len(res)
        for i in range(n_ - 1, 0, -1):
            x = (a * x + c) % mod
            j = x % (i + 1)
            res[i], res[j] = res[j], res[i]
        return res

    idx = det_shuffle(idx)
    nfold = 5
    folds = [idx[k::nfold] for k in range(nfold)]

    C_candidates = [0.003, 0.01, 0.03, 0.1, 0.3, 1.0]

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
            sc = []
            for i in te_idx:
                row = Xtr[i]
                s = 0.0
                for j in range(D):
                    s += w[j] * row[j]
                sc.append(s)
            labs = [ytr[i] for i in te_idx]
            aps.append(ap_from_scores(sc, labs))
        avgap = sum(aps) / len(aps)
        if avgap > bestap:
            bestap = avgap
            bestC = C

    # ---- ensemble final models --------------------------------------
    models = []
    cpos = C_candidates.index(bestC)
    for c in (bestC,
              C_candidates[max(0, cpos - 1)],
              C_candidates[min(len(C_candidates) - 1, cpos + 1)]):
        models.append(newton_logistic(Xtr, ytr, c, iters=35))

    test_scores = []
    for i in range(m):
        row = Xte[i]
        s = 0.0
        for w in models:
            t = 0.0
            for j in range(D):
                t += w[j] * row[j]
            s += t
        test_scores.append(s / len(models))

    order = sorted(range(m), key=lambda i: (-test_scores[i], i))
    return order
