import math
import statistics
from collections import Counter


def rank(train_rows, test_rows):
    # ---------- helpers ----------
    def _quantile_transformer(vals):
        s = sorted(vals)
        n = len(s)
        pos = {}
        for i, v in enumerate(s):
            if v not in pos:
                pos[v] = (i + 1.0) / (n + 1.0)
        return s, pos

    def _lookup_transformer(t, x):
        s, pos = t
        lo, hi = 0, len(s) - 1
        if x <= s[lo]:
            return pos[s[lo]]
        if x >= s[hi]:
            return pos[s[hi]]
        # bisect manual
        while lo + 1 < hi:
            mid = (lo + hi) // 2
            if s[mid] < x:
                lo = mid
            else:
                hi = mid
        a, b = s[lo], s[hi]
        if b == a:
            return pos[a]
        frac = (x - a) / (b - a)
        pa, pb = pos[a], pos[b]
        return pa + frac * (pb - pa)

    def _zscore_transformer(vals):
        mu = statistics.fmean(vals)
        sd = statistics.pstdev(vals) or 1.0
        return mu, sd

    # ---------- preprocessing pipeline definition ----------
    transforms = []  # per feature: list of ('quant', t) / ('log',) / ('sqrt',) etc. applied in order, then z-score

    def build_transforms(train_cols):
        tf = []
        for f in range(8):
            steps = []
            if f in (3, 5, 6, 7):  # skewed: f4,f6,f7,f8 zero-indexed 3,5,6,7
                steps.append('log1p')
            qt = _quantile_transformer(train_cols[f])
            steps.append(('quant', qt))
            zt = _zscore_transformer([_apply_steps(c, steps) for c in train_cols[f]])
            steps.append(('z', zt))
            tf.append(steps)
        return tf

    def _apply_steps(x, steps):
        for st in steps:
            if st == 'log1p':
                x = math.log1p(max(0.0, x))
            elif isinstance(st, tuple) and st[0] == 'quant':
                x = _lookup_transformer(st[1], x)
            elif isinstance(st, tuple) and st[0] == 'z':
                mu, sd = st[1]
                x = (x - mu) / sd
        return x

    def apply_features(row, tf):
        out = []
        for f in range(8):
            v = row[f]
            # log on original raw scale BEFORE quantile: handle negatives safely
            if f in (3, 5, 6, 7):
                v = math.log1p(max(0.0, v))
            steps = tf[f][1:]  # skip 'log1p' marker already applied? keep consistent: apply full list on transformed
            # recompute cleanly:
            x = row[f]
            if f in (3, 5, 6, 7):
                x = math.log1p(max(0.0, x))
            qt = tf[f][0]
            x = _lookup_transformer(qt[1], x)
            mu, sd = tf[f][1]
            x = (x - mu) / sd
            out.append(x)
        return out

    # ---------- load data ----------
    n_train = len(train_rows)
    cols = [[r[f] for r in train_rows] for f in range(8)]
    y = [int(r[8]) for r in train_rows]
    pos_idx = [i for i, v in enumerate(y) if v == 1]

    # class-conditional quantile transforms using ALL training data (both classes)
    tf = []
    for f in range(8):
        raw = cols[f]
        steps_raw = []
        if f in (3, 5, 6, 7):
            steps_raw.append('log1p')
        qt = _quantile_transformer(raw)
        # apply log then quant to get distribution for z
        def one(x, use_log=f in (3, 5, 6, 7)):
            if use_log:
                x = math.log1p(max(0.0, x))
            return _lookup_transformer(qt, x)
        dist = [one(v) for v in raw]
        mu = statistics.fmean(dist)
        sd = statistics.pstdev(dist) or 1.0
        tf.append((qt, (mu, sd)))

    def prep(row):
        out = []
        for f in range(8):
            x = row[f]
            if f in (3, 5, 6, 7):
                x = math.log1p(max(0.0, x))
            qt, (mu, sd) = tf[f]
            x = _lookup_transformer(qt, x)
            out.append((x - mu) / sd)
        return out

    X = [prep(r) for r in train_rows]
    Xt = [prep(r) for r in test_rows]

    # ---------- feature engineering: ratios & interactions ----------
    def extra(v):
        f1, f2, f3, f4, f5, f6, f7, f8 = v
        e = []
        # products of likely complementary features (in z-space approx)
        e.append(f1 * f5)
        e.append(f2 * f6)
        e.append(f1 * f2)
        e.append(f5 * f6)
        e.append(f3 * f7)
        e.append(f4 * f8)
        e.append(f1 + f5)
        e.append(f2 + f6)
        e.append(abs(f4))
        e.append(abs(f8))
        return e

    Xe = [X[i] + extra(X[i]) for i in range(n_train)]
    Xte = [Xt[i] + extra(Xt[i]) for i in range(len(Xt))]

    dim = len(Xe[0])

    # ---------- logistic regression via L-BFGS-ish (plain: use SGD w/ momentum & polyak) ----------
    def fit_logit(Xtr, ytr, C=1.0, iters=4000, lr0=0.5):
        d = len(Xtr[0])
        w = [0.0] * (d + 1)  # last is bias
        n = len(Xtr)
        m = lr0 / max(1.0, C ** 0.5)
        vel = [0.0] * (d + 1)
        beta1 = 0.9
        best_w = w[:]
        for it in range(iters):
            grad = [0.0] * (d + 1)
            loss = 0.0
            # weight decay on params except bias
            for j in range(d):
                grad[j] += w[j] / C
            for i in range(n):
                xi = Xtr[i]
                z = w[d]
                for j in range(d):
                    z += w[j] * xi[j]
                if z > 35:
                    p = 1.0
                elif z < -35:
                    p = 0.0
                else:
                    p = 1.0 / (1.0 + math.exp(-z))
                e = p - ytr[i]
                for j in range(d):
                    grad[j] += e * xi[j]
                grad[d] += e
            invn = 1.0 / n
            # momentum
            for j in range(d + 1):
                vel[j] = beta1 * vel[j] - m * grad[j] * invn
                w[j] += vel[j]
        return w

    def score_logit(w, xv):
        d = len(xv)
        z = w[d]
        for j in range(d):
            z += w[j] * xv[j]
        if z > 35:
            return 1.0
        if z < -35:
            return 0.0
        return 1.0 / (1.0 + math.exp(-z))

    # ---------- KNN on engineered features ----------
    def knn_scores(Xtr, ytr, Xq, k=25):
        from collections import defaultdict
        n = len(Xtr)
        out = []
        for q in Xq:
            # squared euclidean distances (features z-scaled-ish already)
            ds = []
            for i in range(n):
                xi = Xtr[i]
                s = 0.0
                for j in range(len(q)):
                    dd = q[j] - xi[j]
                    s += dd * dd
                ds.append((s, ytr[i]))
            # partial sort top k smallest via heap
            import heapq as _h
            heap = []
            for s, yy in ds:
                if len(heap) < k:
                    _h.heappush(heap, (-s, yy))
                elif s < -heap[0][0]:
                    _h.heapreplace(heap, (-s, yy))
            tot = 0.0
            cnt = 0
            for negs, yy in heap:
                wgt = 1.0 / (math.sqrt(-negs) + 0.5)
                tot += wgt * yy
                cnt += wgt
            out.append(tot / cnt if cnt else 0.5)
        return out

    # ---------- fit models on full training data ----------
    ytr = y
    w1 = fit_logit(Xe, ytr, C=2.0, iters=3500)
    # second logistic with different regularization & only base features
    w2 = fit_logit(X, ytr, C=0.5, iters=3000)

    s1 = [score_logit(w1, xv) for xv in Xte]
    s2 = [score_logit(w2, xt) for xt in Xt]

    # KNN (subsample train for speed if needed; 12528 * 5370 is ~67M dists * dim -> heavy but ok with k-heap? do full)
    s3 = knn_scores(Xe, ytr, Xte, k=30)

    # simple rule-like boost: high f5 & high f1 favor pulsars; combine via logistic of scores
    meta_X = []
    for i in range(len(s1)):
        a, b, c = s1[i], s2[i], s3[i]
        meta_X.append([a, b, c, a * c, min(a, c), max(a, c)])
    # fit logistic on train predictions via out-of-fold quick (use full-train preds)
    t1 = [score_logit(w1, xv) for xv in Xe]
    t2 = [score_logit(w2, xv) for xv in X]
    t3 = knn_scores(Xe, ytr, Xe[:6000], k=30)  # partial for meta-fit speed
    meta_y = ytr[:6000]
    meta_Xfit = []
    for i in range(6000):
        a, b, c = t1[i], t2[i], t3[i]
        meta_Xfit.append([a, b, c, a * c, min(a, c), max(a, c)])
    wm = fit_logit(meta_Xfit, meta_y, C=5.0, iters=2000)

    final = [score_logit(wm, mv) for mv in meta_X]

    order = sorted(range(len(final)), key=lambda i: (-final[i], i))
    return order
