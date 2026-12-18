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


def _logistic_fit(X, y, iters=800, lr=0.5, l2=1e-4):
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


def _tree_gini(idx, X, y):
    n = len(idx)
    if n <= 1:
        return None
    pos = sum(y[i] for i in idx)
    parent_imp = (pos / n) * (1.0 - pos / n)
    if parent_imp < 1e-12:
        return None
    d = len(X[0])
    best_gain = 0.0
    best_feat = -1
    best_thr = 0.0
    for j in range(d):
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


def _build_tree(idx, X, y, depth, max_depth, min_samples):
    node = _Node()
    n = len(idx)
    if n == 0:
        node.prob = 0.5
        return node
    pos = sum(y[i] for i in idx)
    node.prob = pos / n
    if depth >= max_depth or n < min_samples or pos == 0 or pos == n:
        return node
    best = _tree_gini(idx, X, y)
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
    node.left = _build_tree(left_idx, X, y, depth + 1, max_depth, min_samples)
    node.right = _build_tree(right_idx, X, y, depth + 1, max_depth, min_samples)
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

    all_raw = raw_tr + raw_te
    rt_all = _rank_transform(all_raw)
    rt_tr = rt_all[:n_tr]
    rt_te = rt_all[n_tr:]

    pt_tr = _prep_tails(raw_tr)
    pt_te = _prep_tails(raw_te)
    mu2, sd2 = _fit_scaler_matrix(pt_tr)
    st_tr = _standardize_matrix(pt_tr, mu2, sd2)
    st_te = _standardize_matrix(pt_te, mu2, sd2)

    def add_squares(rows):
        out = []
        for r in rows:
            f = list(r)
            d = len(r)
            f.extend([r[j] * r[j] for j in range(d)])
            out.append(f)
        return out

    st_tr2 = add_squares(st_tr)
    st_te2 = add_squares(st_te)

    Xtr = [rt_tr[i] + st_tr2[i] for i in range(n_tr)]
    Xte = [rt_te[i] + st_te2[i] for i in range(n_te)]

    # Logistic on full engineered features
    lg_model = _logistic_fit(Xtr, y, iters=1000, lr=0.5, l2=1e-4)
    p_logit_te = _predict_logistic(Xte, lg_model)

    # Bagged trees
    max_depth = 6
    min_samples = 15
    n_trees = 30
    tree_preds_te = [0.0] * n_te
    for t in range(n_trees):
        bidx = [random.randrange(n_tr) for _ in range(n_tr)]
        Xb = [Xtr[i] for i in bidx]
        yb = [y[i] for i in bidx]
        root = _build_tree(list(range(len(Xb))), Xb, yb, 0, max_depth, min_samples)
        for k in range(n_te):
            tree_preds_te[k] += _tree_predict(root, Xte[k])
    for k in range(n_te):
        tree_preds_te[k] /= n_trees

    # Logistic on rank only
    lg_model_r = _logistic_fit(rt_tr, y, iters=1000, lr=0.5, l2=1e-4)
    p_rank_te = _predict_logistic(rt_te, lg_model_r)

    # Logistic on standardized+squares only
    lg_model_s = _logistic_fit(st_tr2, y, iters=1000, lr=0.5, l2=1e-4)
    p_std_te = _predict_logistic(st_te2, lg_model_s)

    # Ensemble of 4 models
    probs = []
    for k in range(n_te):
        v = (0.35 * p_logit_te[k] + 0.25 * tree_preds_te[k] +
             0.20 * p_rank_te[k] + 0.20 * p_std_te[k])
        probs.append(v)

    order = sorted(range(n_te), key=lambda i: (-probs[i], i))
    return order
