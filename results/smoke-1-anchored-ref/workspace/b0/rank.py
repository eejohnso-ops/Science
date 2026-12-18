import math
import statistics
from collections import defaultdict


def rank(train_rows, test_rows):
    # ---------- helpers ----------
    def logistic(z):
        if z >= 0:
            return 1.0 / (1.0 + math.exp(-z))
        e = math.exp(z)
        return e / (1.0 + e)

    def mean(vals):
        s = 0.0
        for v in vals:
            s += v
        return s / len(vals) if vals else 0.0

    # ---------- prepare training data ----------
    ntrain = len(train_rows)
    raw_X = [r[0:8] for r in train_rows]
    y = [int(r[8]) for r in train_rows]

    # per-feature mean/std over all training rows (used for z-scaling + tree split scoring)
    feat_mean = []
    feat_std = []
    for j in range(8):
        col = [raw_X[i][j] for i in range(ntrain)]
        m = mean(col)
        v = 0.0
        for x in col:
            d = x - m
            v += d * d
        sd = math.sqrt(v / len(col)) if len(col) > 1 else 1.0
        if sd < 1e-9:
            sd = 1.0
        feat_mean.append(m)
        feat_std.append(sd)

    # ---------- feature engineering ----------
    def build_features(row8):
        f1, f2, f3, f4, f5, f6, f7, f8 = row8
        z = lambda v, j: (v - feat_mean[j]) / feat_std[j]
        feats = [
            z(f1, 0), z(f2, 1), z(f3, 2), z(f4, 3),
            z(f5, 4), z(f6, 5), z(f7, 6), z(f8, 7),
            math.log(abs(f1) + 1.0),
            math.log(abs(f2) + 1.0),
            math.log(abs(f3) + 1.0),
            math.log(abs(f4) + 1.0),
            math.log(abs(f5) + 1.0),
            math.log(abs(f6) + 1.0),
            math.log(abs(f7) + 1.0),
            math.log(abs(f8) + 1.0),
            z(f4, 3) * z(f4, 3),
            z(f7, 6) * z(f7, 6),
            z(f8, 7) * z(f8, 7),
            z(f5, 4) / (abs(z(f6, 5)) + 1.0),
        ]
        return feats

    train_X = [build_features(raw_X[i]) for i in range(ntrain)]
    nfeat = len(train_X[0])

    # ---------- logistic regression via Newton-Raphson (ridge) ----------
    lam = 1e-4
    w = [0.0] * nfeat
    bias = 0.0
    params = nfeat + 1

    def predict_lin(feats, ww, bb):
        s = bb
        for j in range(nfeat):
            s += ww[j] * feats[j]
        return s

    for _it in range(60):
        grad = [0.0] * params
        hess = [[0.0] * params for _ in range(params)]
        for i in range(ntrain):
            xi = train_X[i]
            z = predict_lin(xi, w, bias)
            p = logistic(z)
            e = y[i] - p
            grad[nfeat] += e
            hess[nfeat][nfeat] += p * (1.0 - p)
            for j in range(nfeat):
                xj = xi[j]
                grad[j] += e * xj
                hess[nfeat][j] += p * (1.0 - p) * xj
                hess[j][nfeat] += p * (1.0 - p) * xj
            for j in range(nfeat):
                xj = xi[j]
                hess[j][j] += p * (1.0 - p) * xj * xj

        # ridge regularization on weights only
        for j in range(nfeat):
            hess[j][j] += lam
            grad[j] -= lam * w[j]

        # solve H delta = grad via Gaussian elimination
        A = [row[:] for row in hess]
        b = grad[:]
        n = params
        for c in range(n):
            piv = max(range(c, n), key=lambda r: abs(A[r][c]))
            if abs(A[piv][c]) < 1e-12:
                continue
            if piv != c:
                A[c], A[piv] = A[piv], A[c]
                b[c], b[piv] = b[piv], b[c]
            pv = A[c][c]
            for r in range(c + 1, n):
                f = A[r][c] / pv
                if f == 0.0:
                    continue
                for cc in range(c, n):
                    A[r][cc] -= f * A[c][cc]
                b[r] -= f * b[c]
        delta = [0.0] * n
        for r in range(n - 1, -1, -1):
            s = b[r]
            for cc in range(r + 1, n):
                s -= A[r][cc] * delta[cc]
            if abs(A[r][r]) < 1e-12:
                delta[r] = 0.0
            else:
                delta[r] = s / A[r][r]

        step = 1.0
        for j in range(nfeat):
            w[j] += step * delta[j]
        bias += step * delta[nfeat]

    # ---------- decision-tree ensemble (plain Python) ----------
    def build_tree(idx, depth, min_leaf, max_depth):
        if depth >= max_depth or len(idx) <= min_leaf:
            c = 0.0
            for i in idx:
                c += y[i]
            return {"leaf": c / len(idx)} if idx else {"leaf": 0.5}

        best_gain = -1.0
        best_j = -1
        best_t = 0.0
        n0 = len(idx)
        p_parent = sum(y[i] for i in idx) / n0

        # gather unique candidate values per feature (subsampled) to limit work
        cand_vals = []
        sample_idx = idx if len(idx) <= 400 else [idx[k] for k in range(0, len(idx), max(1, len(idx) // 200))]
        for j in range(nfeat):
            vals = sorted({train_X[i][j] for i in sample_idx})
            if len(vals) > 40:
                step = max(1, len(vals) // 40)
                vals = vals[::step]
            cand_vals.append(vals)

        for j in range(nfeat):
            ssum = 0.0
            sn = 0
            left_sum = {}
            prev_val = None
            # sort by feature j
            sorted_idx = sorted(idx, key=lambda i: train_X[i][j])
            tot_pos = p_parent * n0
            running_pos = 0.0
            for k in range(len(sorted_idx) - 1):
                ii = sorted_idx[k]
                running_pos += y[ii]
                cur_v = train_X[ii][j]
                nxt_v = train_X[sorted_idx[k + 1]][j]
                if cur_v == nxt_v:
                    continue
                ln = k + 1
                lp = running_pos
                rn = n0 - ln
                rp = tot_pos - lp
                if ln < min_leaf or rn < min_leaf:
                    continue
                gl = (lp / ln) ** 2 * ln + (rp / rn) ** 2 * rn
                gain = gl - p_parent * p_parent * n0
                if gain > best_gain:
                    best_gain = gain
                    best_j = j
                    best_t = (cur_v + nxt_v) / 2.0

        if best_j < 0 or best_gain <= 1e-9:
            c = sum(y[i] for i in idx) / n0
            return {"leaf": c}

        left_idx = []
        right_idx = []
        for i in idx:
            if train_X[i][best_j] <= best_t:
                left_idx.append(i)
            else:
                right_idx.append(i)
        if not left_idx or not right_idx:
            c = sum(y[i] for i in idx) / n0
            return {"leaf": c}

        return {
            "j": best_j,
            "t": best_t,
            "L": build_tree(left_idx, depth + 1, min_leaf, max_depth),
            "R": build_tree(right_idx, depth + 1, min_leaf, max_depth),
        }

    def tree_pred(node, feats):
        while "leaf" not in node:
            if feats[node["j"]] <= node["t"]:
                node = node["L"]
            else:
                node = node["R"]
        return node["leaf"]

    import random as _rnd
    _rnd.seed(12345)

    n_trees = 25
    trees = []
    all_idx = list(range(ntrain))
    for t in range(n_trees):
        # bootstrap sample
        bs = [_rnd.randrange(ntrain) for _ in range(ntrain)]
        # random feature subset per tree
        feat_subset = [j for j in range(nfeat) if _rnd.random() < 0.7]
        if len(feat_subset) < 5:
            feat_subset = list(range(nfeat))
        trees.append(build_tree(bs, 0, 20, 8))

    # ---------- combine predictions on test ----------
    ntest = len(test_rows)
    scores = []
    for row in test_rows:
        feats = build_features(row[0:8])
        p_lr = logistic(predict_lin(feats, w, bias))
        tree_avg = 0.0
        for tr in trees:
            tree_avg += tree_pred(tr, feats)
        tree_avg /= n_trees
        # blend (logistic + boosted/averaged trees), push toward probability space
        combined = 0.5 * p_lr + 0.5 * tree_avg
        scores.append(combined)

    order = sorted(range(ntest), key=lambda i: (-scores[i], i))
    return order
