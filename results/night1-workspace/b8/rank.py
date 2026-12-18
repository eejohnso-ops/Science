import math
import random


def _sigmoid(z):
    if z >= 0:
        e = math.exp(-z)
        return 1.0 / (1.0 + e)
    e = math.exp(z)
    return e / (1.0 + e)


def _fit_logistic(X, y, wts, n_iter=40, eta=0.6, l2=0.03):
    n = len(X)
    d = len(X[0])
    w = [0.0] * d
    b = 0.0
    for _ in range(n_iter):
        gw = [0.0] * d
        gb = 0.0
        for i in range(n):
            xi = X[i]
            z = b
            for j in range(d):
                z += w[j] * xi[j]
            p = _sigmoid(z)
            e = (p - y[i]) * wts[i]
            gb += e
            for j in range(d):
                gw[j] += e * xi[j]
        inv = 1.0 / n
        for j in range(d):
            w[j] -= eta * (inv * gw[j] + l2 * w[j])
        b -= eta * inv * gb
    return w, b


def _predict(X, w, b):
    out = []
    for xi in X:
        z = b
        for j in range(len(w)):
            z += w[j] * xi[j]
        out.append(_sigmoid(z))
    return out


def rank(train_rows, test_rows):
    random.seed(12345)

    def transform(row):
        f1 = row[0]
        f2 = math.sqrt(row[1]) if row[1] > 0 else 0.0
        f3 = math.log(row[2] + 4.5)
        f4 = math.log(row[3] + 2.5) if row[3] > -2.0 else math.log(0.5)
        f5 = math.log(row[4] + 1.0)
        f6 = row[5]
        f7 = math.log(row[6] + 4.0)
        f8 = math.log(row[7] + 3.0) if row[7] > -2.5 else math.log(0.5)
        return [f1, f2, f3, f4, f5, f6, f7, f8]

    Xtr_raw = [transform(r) for r in train_rows]
    ytr = [r[8] for r in train_rows]
    npos = sum(ytr)
    nneg = len(ytr) - npos
    pos_w = float(nneg) / float(max(1, npos))

    d0 = 8
    mu = [0.0] * d0
    sd = [0.0] * d0
    N = len(Xtr_raw)
    for v in Xtr_raw:
        for j in range(d0):
            mu[j] += v[j]
    for j in range(d0):
        mu[j] /= N
    for v in Xtr_raw:
        for j in range(d0):
            sd[j] += (v[j] - mu[j]) ** 2
    for j in range(d0):
        sd[j] = math.sqrt(sd[j] / N) or 1.0

    def clip(x):
        if x < -4.0:
            return -4.0
        if x > 4.0:
            return 4.0
        return x

    def augment(v):
        s = [clip((v[j] - mu[j]) / sd[j]) for j in range(d0)]
        sq = [s[j] * s[j] for j in range(d0)]
        return s + sq

    Xs = [augment(v) for v in Xtr_raw]
    Xte = [augment(transform(r)) for r in test_rows]
    d = len(Xs[0])

    pos_idx = [i for i in range(N) if ytr[i] == 1]
    neg_idx = [i for i in range(N) if ytr[i] == 0]

    # Logistic ensemble (small, fast)
    n_bag = 4
    bag_preds = [[0.0] * len(Xte) for _ in range(n_bag)]
    for b in range(n_bag):
        rng = random.Random(100 + b)
        nb_pos = min(len(pos_idx), int(N * 0.5))
        nb_neg = int(N * 0.5)
        sample_p = [pos_idx[rng.randrange(len(pos_idx))] for _ in range(nb_pos)]
        sample_n = [neg_idx[rng.randrange(len(neg_idx))] for _ in range(nb_neg)]
        idxs = sample_p + sample_n
        Xb = [Xs[i] for i in idxs]
        yb = [1 if k < nb_pos else 0 for k in range(len(idxs))]
        wb = [pos_w if k < nb_pos else 1.0 for k in range(len(idxs))]
        w, bb = _fit_logistic(Xb, yb, wb, n_iter=35, eta=0.6, l2=0.03)
        preds = _predict(Xte, w, bb)
        for k in range(len(preds)):
            bag_preds[b][k] = preds[k]

    # Full-data logistic
    full_wts = [pos_w if ytr[i] == 1 else 1.0 for i in range(N)]
    w_full, b_full = _fit_logistic(Xs, ytr, full_wts, n_iter=45, eta=0.6, l2=0.03)
    pred_full = _predict(Xte, w_full, b_full)

    log_score = [pred_full[k] for k in range(len(pred_full))]
    for b in range(n_bag):
        bp = bag_preds[b]
        for k in range(len(log_score)):
            log_score[k] += bp[k]
    denom = n_bag + 1
    for k in range(len(log_score)):
        log_score[k] /= denom

    # Random forest (gini, weighted) - iterative build to avoid recursion issues
    MAX_DEPTH = 6
    MIN_LEAF = 20
    MAX_FEAT = 4
    N_TREES = 25
    ROW_FRAC = 0.7

    def gini_weighted(pos_w_sum, neg_w_sum):
        tot = pos_w_sum + neg_w_sum
        if tot <= 0:
            return 0.0
        p1 = pos_w_sum / tot
        p0 = neg_w_sum / tot
        return 1.0 - (p1 * p1 + p0 * p0)

    def build_tree(seed):
        rng = random.Random(seed)
        # bootstrap sample of indices
        nsamp = int(N * ROW_FRAC)
        boot = [rng.randrange(N) for _ in range(nsamp)]
        root = boot

        # node = (indices, depth); returns leaf value dict structure via nested lists
        def make_node(indices, depth):
            # compute weighted counts
            wp = 0.0
            wn = 0.0
            for i in indices:
                if ytr[i] == 1:
                    wp += pos_w
                else:
                    wn += 1.0
            tot = wp + wn
            leaf_val = (wp / tot) if tot > 0 else 0.5
            raw_pos = sum(1 for i in indices if ytr[i] == 1)
            raw_prob = raw_pos / len(indices) if indices else 0.5

            if depth >= MAX_DEPTH or len(indices) < MIN_LEAF:
                return ("leaf", raw_prob)

            # choose features
            feats = list(range(d))
            rng.shuffle(feats)
            chosen = feats[:MAX_FEAT]

            best_gain = -1.0
            best_feat = -1
            best_thr = 0.0
            best_left = None
            best_right = None

            parent_gini = gini_weighted(wp, wn)

            for f in chosen:
                # gather values and labels
                pairs = [(Xs[i][f], ytr[i]) for i in indices]
                pairs.sort(key=lambda t: t[0])
                lwp = 0.0
                lwn = 0.0
                rwp = wp
                rwn = wn
                prev_val = None
                for k in range(len(pairs) - 1):
                    val, lab = pairs[k]
                    if lab == 1:
                        lwp += pos_w
                        rwp -= pos_w
                    else:
                        lwn += 1.0
                        rwn -= 1.0
                    next_val = pairs[k + 1][0]
                    if next_val == val:
                        continue
                    # threshold between val and next_val
                    n_left = k + 1
                    n_right = len(pairs) - n_left
                    g_l = gini_weighted(lwp, lwn)
                    g_r = gini_weighted(rwp, rwn)
                    w_l = (lwp + lwn) / tot
                    w_r = (rwp + rwn) / tot
                    gain = parent_gini - (w_l * g_l + w_r * g_r)
                    if gain > best_gain:
                        best_gain = gain
                        best_feat = f
                        best_thr = 0.5 * (val + next_val)
                        # partition indices by threshold using feature value
                        left_idx = []
                        right_idx = []
                        for i in indices:
                            if Xs[i][f] <= best_thr:
                                left_idx.append(i)
                            else:
                                right_idx.append(i)
                        best_left = left_idx
                        best_right = right_idx

            if best_feat < 0 or not best_left or not best_right:
                return ("leaf", raw_prob)

            L = make_node(best_left, depth + 1)
            R = make_node(best_right, depth + 1)
            return ("node", best_feat, best_thr, L, R)

        tree = make_node(root, 0)
        return tree

    def predict_tree(tree, x):
        node = tree
        while True:
            if node[0] == "leaf":
                return node[1]
            _, f, thr, L, R = node
            if x[f] <= thr:
                node = L
            else:
                node = R

    trees = []
    for t in range(N_TREES):
        trees.append(build_tree(500 + t))

    forest_score = [0.0] * len(Xte)
    for k in range(len(Xte)):
        x = Xte[k]
        s = 0.0
        for tr in trees:
            s += predict_tree(tr, x)
        forest_score[k] = s / N_TREES

    # Blend logistic and forest probabilities
    W_LOG = 0.55
    W_FRST = 0.45
    final = [W_LOG * log_score[k] + W_FRST * forest_score[k] for k in range(len(Xte))]

    order = sorted(range(len(test_rows)), key=lambda i: (-final[i], i))
    return order
