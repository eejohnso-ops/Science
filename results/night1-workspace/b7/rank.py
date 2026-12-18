import math
import random

SEED = 20240617


def _rankdata(vals):
    n = len(vals)
    if n == 0:
        return []
    idx = sorted(range(n), key=lambda i: vals[i])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and vals[idx[j + 1]] == vals[idx[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[idx[k]] = avg
        i = j + 1
    return ranks


def _rank_transform(X):
    n = len(X)
    if n == 0:
        return []
    d = len(X[0])
    cols = [[X[i][j] for i in range(n)] for j in range(d)]
    rank_cols = []
    for c in cols:
        r = _rankdata(c)
        m = len(r)
        if m <= 1:
            rank_cols.append([0.0] * n)
        else:
            inv = 1.0 / (m - 1)
            rank_cols.append([(v - 1.0) * inv for v in r])
    out = []
    for i in range(n):
        row = [rank_cols[j][i] for j in range(d)]
        out.append(row)
    return out


def _fit_scaler_matrix(rows):
    if not rows:
        return [], []
    n = len(rows)
    d = len(rows[0])
    mu = [0.0] * d
    for r in rows:
        for j in range(d):
            mu[j] += r[j]
    for j in range(d):
        mu[j] /= n
    sd = [1e-9] * d
    for r in rows:
        for j in range(d):
            sd[j] += (r[j] - mu[j]) ** 2
    for j in range(d):
        sd[j] = math.sqrt(sd[j] / n)
        if sd[j] < 1e-9:
            sd[j] = 1.0
    return mu, sd


def _standardize_matrix(rows, mu, sd):
    out = []
    for r in rows:
        row = [(r[j] - mu[j]) / sd[j] for j in range(len(r))]
        out.append(row)
    return out


def _prep_tails(rows):
    out = []
    for r in rows:
        row = list(r[:8])
        for j in (3, 6, 7):
            v = row[j]
            if v > 0:
                row[j] = math.log1p(v)
            else:
                row[j] = -math.log1p(-v)
        out.append(row)
    return out


def _logistic_fit(X, y, iters=1500, lr=0.3, l2=1e-4):
    n = len(X)
    if n == 0:
        return [0.0]
    d = len(X[0])
    w = [0.0] * (d + 1)
    pos = sum(y)
    neg = n - pos
    if pos == 0 or neg == 0:
        return w
    cw_pos = n / (2.0 * pos)
    cw_neg = n / (2.0 * neg)
    for it in range(iters):
        grad = [0.0] * (d + 1)
        for i in range(n):
            xi = X[i]
            z = w[d]
            for j in range(d):
                z += w[j] * xi[j]
            if z > 35:
                p = 1.0
            elif z < -35:
                p = 0.0
            else:
                p = 1.0 / (1.0 + math.exp(-z))
            yi = y[i]
            cw = cw_pos if yi == 1 else cw_neg
            e = (p - yi) * cw
            for j in range(d):
                grad[j] += e * xi[j]
            grad[d] += e
        step = lr / n
        for j in range(d + 1):
            if j < d:
                w[j] -= step * (grad[j] + l2 * n * w[j])
            else:
                w[j] -= step * grad[j]
    return w


def _predict_logistic(X, model):
    d = len(model) - 1
    out = []
    for xi in X:
        z = model[d]
        for j in range(d):
            z += model[j] * xi[j]
        if z > 35:
            out.append(1.0)
        elif z < -35:
            out.append(0.0)
        else:
            out.append(1.0 / (1.0 + math.exp(-z)))
    return out


class _Node:
    __slots__ = ('feat', 'thr', 'left', 'right', 'prob')

    def __init__(self):
        self.feat = -1
        self.thr = 0.0
        self.left = None
        self.right = None
        self.prob = 0.5


def _tree_gini_subset(idx, X, y, feat_indices):
    n = len(idx)
    if n <= 1:
        return None
    pos = sum(y[i] for i in idx)
    parent_imp = (pos / n) * (1.0 - pos / n)
    if parent_imp < 1e-12:
        return None
    best_gain = 0.0
    best_feat = -1
    best_thr = 0.0
    for j in feat_indices:
        vals = [(X[i][j], i) for i in idx]
        vals.sort(key=lambda t: t[0])
        m = len(vals)
        if m <= 1:
            continue
        seen_thrs = set()
        left_pos = 0
        for s in range(m - 1):
            prev_v = vals[s][0]
            cur_v = vals[s + 1][0]
            if y[vals[s][1]] == 1:
                left_pos += 1
            if prev_v == cur_v:
                continue
            mid = (prev_v + cur_v) * 0.5
            if mid in seen_thrs:
                continue
            seen_thrs.add(mid)
            left_n = s + 1
            right_n = n - left_n
            if left_n <= 0 or right_n <= 0:
                continue
            right_pos = pos - left_pos
            li = (left_pos / left_n) * (1.0 - left_pos / left_n)
            ri = (right_pos / right_n) * (1.0 - right_pos / right_n)
            imp = (left_n / n) * li + (right_n / n) * ri
            gain = parent_imp - imp
            if gain > best_gain:
                best_gain = gain
                best_feat = j
                best_thr = mid
    if best_feat < 0:
        return None
    return (best_feat, best_thr)


def _build_tree(idx, X, y, depth, max_depth, min_samples, feat_indices):
    node = _Node()
    n = len(idx)
    if n == 0:
        node.prob = 0.5
        return node
    pos = sum(y[i] for i in idx)
    node.prob = pos / n
    if depth >= max_depth or n < min_samples or pos == 0 or pos == n:
        return node
    best = _tree_gini_subset(idx, X, y, feat_indices)
    if best is None:
        return node
    feat, thr = best
    left_idx = []
    right_idx = []
    for i in idx:
        if X[i][feat] <= thr:
            left_idx.append(i)
        else:
            right_idx.append(i)
    if not left_idx or not right_idx:
        return node
    node.feat = feat
    node.thr = thr
    d = len(X[0])
    n_feat = max(2, int(math.sqrt(d)))
    all_feats = list(feat_indices)
    random.shuffle(all_feats)
    cf = all_feats[:n_feat] if len(all_feats) >= n_feat else feat_indices
    node.left = _build_tree(left_idx, X, y, depth + 1, max_depth, min_samples, cf)
    node.right = _build_tree(right_idx, X, y, depth + 1, max_depth, min_samples, cf)
    return node


def _tree_predict(node, x):
    cur = node
    while cur.feat >= 0:
        if x[cur.feat] <= cur.thr:
            cur = cur.left
        else:
            cur = cur.right
    return cur.prob


def rank(train_rows, test_rows):
    random.seed(SEED)

    n_te = len(test_rows)
    n_tr = len(train_rows)

    raw_tr = [list(r[:8]) for r in train_rows]
    raw_te = [list(r[:8]) for r in test_rows]
    y = [int(r[8]) for r in train_rows]

    # Feature set 1: rank transform only
    all_raw = raw_tr + raw_te
    rt_all = _rank_transform(all_raw)
    rt_tr = rt_all[:n_tr]
    rt_te = rt_all[n_tr:]

    # Feature set 2: tail-tamed standardized
    pt_tr = _prep_tails(raw_tr)
    pt_te = _prep_tails(raw_te)
    mu2, sd2 = _fit_scaler_matrix(pt_tr)
    st_tr = _standardize_matrix(pt_tr, mu2, sd2)
    st_te = _standardize_matrix(pt_te, mu2, sd2)

    # Feature set 3: rank + standardized combined (16 features)
    X3tr = [rt_tr[i] + st_tr[i] for i in range(n_tr)]
    X3te = [rt_te[i] + st_te[i] for i in range(n_te)]

    # Model A: Logistic on rank features only (8 features)
    lg_A = _logistic_fit(rt_tr, y, iters=1500, lr=0.3, l2=1e-4)
    pA_te = _predict_logistic(rt_te, lg_A)

    # Model B: Logistic on standardized tail-tamed features (8 features)  
    lg_B = _logistic_fit(st_tr, y, iters=1500, lr=0.3, l2=1e-4)
    pB_te = _predict_logistic(st_te, lg_B)

    # Model C: Logistic on combined rank+std (16 features)
    lg_C = _logistic_fit(X3tr, y, iters=1500, lr=0.3, l2=1e-4)
    pC_te = _predict_logistic(X3te, lg_C)

    # Model D: Random forest on combined features with more trees and deeper depth
    max_depth = 8
    min_samples = 10
    n_trees = 70
    tree_preds_te = [0.0] * n_te
    d3 = len(X3tr[0])
    
    for t in range(n_trees):
        bidx = [random.randrange(n_tr) for _ in range(n_tr)]
        Xb = [X3tr[i] for i in bidx]
        yb = [y[i] for i in bidx]
        all_feats = list(range(d3))
        random.shuffle(all_feats)
        n_feat = max(2, int(math.sqrt(d3)))
        feats = all_feats[:n_feat]
        root = _build_tree(list(range(len(Xb))), Xb, yb, 0, max_depth, min_samples, feats)
        for k in range(n_te):
            tree_preds_te[k] += _tree_predict(root, X3te[k])
    for k in range(n_te):
        tree_preds_te[k] /= n_trees

    # Model E: Another logistic with different hyperparams on combined
    lg_E = _logistic_fit(X3tr, y, iters=2000, lr=0.2, l2=5e-4)
    pE_te = _predict_logistic(X3te, lg_E)

    # Model F: Logistic on rank features with different params
    lg_F = _logistic_fit(rt_tr, y, iters=2000, lr=0.25, l2=5e-4)
    pF_te = _predict_logistic(rt_te, lg_F)

    # Ensemble - weight more heavily toward models that use rank features which capture monotone relationships well
    probs = []
    for k in range(n_te):
        v = (0.12 * pA_te[k] + 0.12 * pB_te[k] + 0.22 * pC_te[k] + 
             0.28 * tree_preds_te[k] + 0.13 * pE_te[k] + 0.13 * pF_te[k])
        probs.append(v)

    order = sorted(range(n_te), key=lambda i: (-probs[i], i))
    return order
