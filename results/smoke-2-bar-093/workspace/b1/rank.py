import math
import random
import statistics
from collections import defaultdict

SEED = 20240617


def _rankdata(vals):
    n = len(vals)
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
    cols = list(zip(*X))
    out = []
    for c in cols:
        r = _rankdata(list(c))
        m = len(r)
        if m <= 1:
            out.append([0.0] * len(X))
        else:
            inv = 1.0 / (m - 1)
            out.append([(v - 1.0) * inv for v in r])
    return list(zip(*out))


def _fit_scaler(train_rows):
    cols = [[r[i] for r in train_rows] for i in range(8)]
    mu = [statistics.mean(c) for c in cols]
    sd = []
    for c in cols:
        s = statistics.pstdev(c)
        if s < 1e-9:
            s = 1.0
        sd.append(s)
    return mu, sd


def _standardize(rows, mu, sd):
    out = []
    for r in rows:
        row = [0.0] * 8
        for j in range(8):
            row[j] = (r[j] - mu[j]) / sd[j]
        out.append(row)
    return out


def _log1p_skew(X, idx):
    # apply log1p on a shifted version of skewed features to tame tails
    m = min(min(r[idx] for r in X), 0.0)
    shift = 1.0 - m if m < 0 else 0.0
    out = []
    for r in X:
        row = list(r)
        v = r[idx] + shift
        row[idx] = math.log1p(v) if v > -1e-9 else 0.0
        out.append(row)
    return out


def _build_features(train_rows, test_rows):
    """Return (Xtr, Xte, y) with engineered features."""
    # raw values
    raw_tr = [list(r[:8]) for r in train_rows]
    raw_te = [list(r[:8]) for r in test_rows]
    y = [int(r[8]) for r in train_rows]

    mu, sd = _fit_scaler(train_rows)

    # combined dataset for rank transform (fit on train+test jointly is fine:
    # ranks are monotone per-feature and don't leak labels)
    allX = raw_tr + raw_te
    rt_all = _rank_transform(allX)
    rt_tr = rt_all[:len(raw_tr)]
    rt_te = rt_all[len(raw_tr):]

    # standardized (with mild tail transforms on f4, f7, f8 before scaling)
    def prep(rows):
        out = []
        for r in rows:
            row = list(r)
            # tame extreme skew/kurt tails
            for j in (3, 6, 7):
                v = row[j]
                if v > 0:
                    row[j] = math.log1p(v)
                else:
                    row[j] = -math.log1p(-v)
            out.append(row)
        return out

    pt_tr = prep(raw_tr)
    pt_te = prep(raw_te)
    mu2, sd2 = _fit_scaler_from_matrix(pt_tr)
    st_tr = _standardize_matrix(pt_tr, mu2, sd2)
    st_te = _standardize_matrix(pt_te, mu2, sd2)

    # polynomial/interaction features on standardized set (degree 2 selected)
    def poly(rows):
        out = []
        for r in rows:
            f = list(r)
            # squares
            f.extend([r[j] * r[j] for j in range(8)])
            # key interactions
            f.append(r[0] * r[4])
            f.append(r[1] * r[5])
            f.append(r[3] * r[7])
            f.append(r[2] * r[6])
            out.append(f)
        return out

    p_tr = poly(st_tr)
    p_te = poly(st_te)

    # combine: rank features + poly(std) features
    Xtr = [rt_tr[i] + p_tr[i] for i in range(len(rt_tr))]
    Xte = [rt_te[i] + p_te[i] for i in range(len(rt_te))]
    return Xtr, Xte, y


def _fit_scaler_from_matrix(rows):
    if not rows:
        return [0.0] * 8, [1.0] * 8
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
        row = [0.0] * len(r)
        for j in range(len(r)):
            row[j] = (r[j] - mu[j]) / sd[j]
        out.append(row)
    return out


def _logistic_fit(X, y, iters=2000, lr=0.3, l2=1e-4):
    n = len(X)
    if n == 0:
        return [0.0] * (len(X[0]) + 1)
    d = len(X[0])
    w = [0.0] * (d + 1)
    bias = 0.0
    # compute class weights to handle imbalance
    pos = sum(y)
    neg = n - pos
    if pos == 0 or neg == 0:
        return w
    cw_pos = n / (2.0 * pos)
    cw_neg = n / (2.0 * neg)
    for it in range(iters):
        grad = [0.0] * (d + 1)
        gbias = 0.0
        for i in range(n):
            xi = X[i]
            z = bias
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
            gbias += e
        # update with l2 on weights only
        step = lr / n
        for j in range(d):
            w[j] -= step * (grad[j] + l2 * n * w[j])
        bias -= step * gbias
    return w + [bias]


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


def _tree_gini(idx, X, y):
    # split feature search via threshold candidates (quantiles)
    best_gain = 0.0
    best_feat = -1
    best_thr = 0.0
    n = len(idx)
    if n <= 1:
        return None
    pos = sum(y[i] for i in idx)
    parent_imp = (pos / n) * (1 - pos / n)
    if parent_imp == 0:
        return None
    # candidate thresholds per feature from sorted unique values (sampled)
    d = len(X[0])
    for j in range(d):
        vals = [(X[i][j], i) for i in idx]
        vals.sort()
        # sample up to 30 thresholds
        m = len(vals)
        if m <= 1:
            continue
        steps = min(30, m - 1)
        seen = set()
        for s in range(1, m):
            step_idx = int(s * (m - 1) / max(steps, 1))
            thr = vals[step_idx][0]
            if thr in seen:
                continue
            # midpoint between consecutive distinct values
            prev = vals[step_idx - 1][0]
            if prev == thr:
                continue
            seen.add(thr)
            mid = (prev + thr) / 2.0
            left_pos = 0
            left_n = 0
            for k in range(s):
                if y[vals[k][1]] == 1:
                    left_pos += 1
                left_n += 1
            right_n = n - left_n
            if left_n == 0 or right_n == 0:
                continue
            right_pos = pos - left_pos
            li = (left_pos / left_n) * (1 - left_pos / left_n)
            ri = (right_pos / right_n) * (1 - right_pos / right_n)
            imp = (left_n / n) * li + (right_n / n) * ri
            gain = parent_imp - imp
            if gain > best_gain:
                best_gain = gain
                best_feat = j
                best_thr = mid
    if best_feat < 0:
        return None
    return (best_feat, best_thr, best_gain)


def _split_idx(idx, feat, thr):
    left = []
    right = []
    for i in idx:
        if i[0] <= thr:
            left.append(i)
        else:
            right.append(i)
    return left, right


class Node:
    __slots__ = ('feat', 'thr', 'left', 'right', 'prob')

    def __init__(self):
        self.feat = -1
        self.thr = 0.0
        self.left = None
        self.right = None
        self.prob = 0.0


def _build_tree(idx, X, y, depth, max_depth, min_samples):
    node = Node()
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
    feat, thr, gain = best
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

    Xtr, Xte, y = _build_features(train_rows, test_rows)

    d = len(Xtr[0])

    # model 1: logistic on engineered features
    lg_model = _logistic_fit(Xtr, y, iters=2500, lr=0.3, l2=1e-4)
    p_logit_tr = _predict_logistic(Xtr, lg_model)
    p_logit_te = _predict_logistic(Xte, lg_model)

    # model 2: bagged shallow trees (bootstrap), prob average
    n_tr = len(Xtr)
    max_depth = 6
    min_samples = 15
    n_trees = 40
    tree_preds_te = [0.0] * n_te
    for t in range(n_trees):
        # bootstrap sample with replacement, stratified-ish by keeping class balance roughly via resample of indices
        bidx = [random.randrange(n_tr) for _ in range(n_tr)]
        Xb = [Xtr[i] for i in bidx]
        yb = [y[i] for i in bidx]
        root = _build_tree(list(range(len(Xb))), Xb, yb, 0, max_depth, min_samples)
        for k in range(n_te):
            tree_preds_te[k] += _tree_predict(root, Xte[k])
    for k in range(n_te):
        tree_preds_te[k] /= n_trees

    # model 3: simple single-feature rank scores averaged with weights learned from logistic? Instead add a second logistic on standardized-only features.
    mu, sd = _fit_scaler(train_rows)
    st_tr2 = _standardize(train_rows, mu, sd)
    st_te2 = _standardize(test_rows, mu, sd)
    # add mild log transforms for tail features then rescale
    def prep2(rows):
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
    pt2_tr = prep2(train_rows)
    pt2_te = prep2(test_rows)
    mu3, sd3 = _fit_scaler_from_matrix(pt2_tr)
    st3_tr = _standardize_matrix(pt2_tr, mu3, sd3)
    st3_te = _standardize_matrix(pt2_te, mu3, sd3)
    lg_model2 = _logistic_fit(st3_tr, y, iters=2500, lr=0.4, l2=1e-4)
    p_logit2_te = _predict_logistic(st3_te, lg_model2)

    # ensemble: average probabilities
    probs = []
    for k in range(n_te):
        v = 0.5 * p_logit_te[k] + 0.3 * tree_preds_te[k] + 0.2 * p_logit2_te[k]
        probs.append(v)

    # order descending by probability; stable tie-break by index
    order = sorted(range(n_te), key=lambda i: (-probs[i], i))
    return order
