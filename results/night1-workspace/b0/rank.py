import math


def rank(train_rows, test_rows):
    n = len(train_rows)
    nt = len(test_rows)
    F = 8

    # ---- robust preprocessing: median/MAD + log1p on skewed features ----
    raw_cols = [[train_rows[r][f] for r in range(n)] for f in range(F)]

    def _median(s):
        L = len(s)
        if L % 2:
            return s[L // 2]
        return 0.5 * (s[L // 2 - 1] + s[L // 2])

    skew = [False] * F
    med = [0.0] * F
    scale = [1.0] * F
    for f in range(F):
        col = raw_cols[f]
        if f in (3, 5, 6, 7):
            skew[f] = True
        srt = sorted(col)
        m = _median(srt)
        dev = sorted(abs(v - m) for v in col)
        med[f] = m
        scale[f] = (_median(dev) * 1.4826) or 1.0

    def prep(row):
        out = [0.0] * F
        for f in range(F):
            x = row[f]
            if skew[f]:
                x = math.log1p(max(0.0, x))
            base = med[f]
            if skew[f]:
                # recompute median in log space quickly from stored raw med (approx ok)
                base = math.log1p(max(0.0, med[f]))
            out[f] = (x - base) / scale[f]
        return out

    def extra(v):
        f1, f2, f3, f4, f5, f6, f7, f8 = v
        return [
            f1 * f5,
            f2 * f6,
            f1 + f5,
            f2 + f6,
            f3 * f7,
            f4 * f8,
            abs(f4),
            abs(f8),
        ]

    X = []
    for r in train_rows:
        b = prep(r)
        X.append(b + extra(b))
    Xt = [prep(r) for r in test_rows]
    Xte_eng = [b + extra(b) for b in Xt]

    y = [int(r[8]) for r in train_rows]
    dim = len(X[0])

    # ---- logistic regression (SGD w/ momentum, modest iters) ----
    def fit_logit(Xtr, ytr, C=1.0, iters=500, lr=0.3):
        d = len(Xtr[0])
        w = [0.0] * (d + 1)
        vel = [0.0] * (d + 1)
        beta = 0.9
        nn = len(Xtr)
        for _ in range(iters):
            grad = [0.0] * (d + 1)
            for j in range(d):
                grad[j] += w[j] / C
            for i in range(nn):
                xi = Xtr[i]
                z = w[d]
                for j in range(d):
                    z += w[j] * xi[j]
                if z > 30:
                    p = 1.0
                elif z < -30:
                    p = 0.0
                else:
                    p = 1.0 / (1.0 + math.exp(-z))
                e = p - ytr[i]
                for j in range(d):
                    grad[j] += e * xi[j]
                grad[d] += e
            invn = lr / nn
            for j in range(d + 1):
                vel[j] = beta * vel[j] - invn * grad[j]
                w[j] += vel[j]
        return w

    def score_logit(w, xv):
        d = len(xv)
        z = w[d]
        for j in range(d):
            z += w[j] * xv[j]
        if z > 30:
            return 1.0
        if z < -30:
            return 0.0
        return 1.0 / (1.0 + math.exp(-z))

    # model A: engineered features
    wA = fit_logit(X, y, C=2.0, iters=500, lr=0.3)
    sA = [score_logit(wA, v) for v in Xte_eng]

    # model B: base z-features only
    wB = fit_logit([prep(r) for r in train_rows], y, C=0.7, iters=450, lr=0.3)
    sB = [score_logit(wB, v) for v in Xt]

    # ---- k-NN on engineered features (small k) ----
    import heapq as _h
    k = 12
    nX = len(X)
    sC = []
    for q in Xte_eng:
        heap = []
        for i in range(nX):
            xi = X[i]
            s = 0.0
            for j in range(dim):
                dd = q[j] - xi[j]
                s += dd * dd
            if len(heap) < k:
                _h.heappush(heap, (-s, y[i]))
            elif s < -heap[0][0]:
                _h.heapreplace(heap, (-s, y[i]))
        tot = 0.0
        cnt = 0.0
        for negs, yy in heap:
            wgt = 1.0 / (math.sqrt(-negs) + 0.75)
            tot += wgt * yy
            cnt += wgt
        sC.append(tot / cnt if cnt else 0.5)

    # ---- blend via small logistic on the three signals (meta-fit on train subset) ----
    tA = [score_logit(wA, v) for v in X]
    tB = [score_logit(wB, prep(r)) for r in train_rows]
    idxs = list(range(0, nX, 3))[:4200]
    tC = []
    for i in idxs:
        q = X[i]
        heap = []
        for j in range(nX):
            if j == i:
                continue
            xi = X[j]
            s = 0.0
            for d2 in range(dim):
                dd = q[d2] - xi[d2]
                s += dd * dd
            if len(heap) < k:
                _h.heappush(heap, (-s, y[j]))
            elif s < -heap[0][0]:
                _h.heapreplace(heap, (-s, y[j]))
        tot = 0.0
        cnt = 0.0
        for negs, yy in heap:
            wgt = 1.0 / (math.sqrt(-negs) + 0.75)
            tot += wgt * yy
            cnt += wgt
        tC.append(tot / cnt if cnt else 0.5)

    def meta_feats(a, b, c):
        return [a, b, c, a * c, min(a, c), max(a, c)]

    Xmeta = []
    Ymeta = []
    for i, gi in enumerate(idxs):
        Xmeta.append(meta_feats(tA[gi], tB[gi], tC[i]))
        Ymeta.append(y[gi])
    wM = fit_logit(Xmeta, Ymeta, C=5.0, iters=400, lr=0.25)

    final = [score_logit(wM, meta_feats(sA[i], sB[i], sC[i])) for i in range(nt)]

    order = sorted(range(nt), key=lambda i: (-final[i], i))
    return order
