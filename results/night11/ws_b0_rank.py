import math
import random


def _featurize(objs):
    n = len(objs)
    NF = 56
    F = [[0.0] * NF for _ in range(n)]
    for k in range(n):
        o = objs[k]
        u, g, r, i, z = o['u'], o['g'], o['r'], o['i'], o['z']
        ue, ge, re_, ie, ze = o['ue'], o['ge'], o['re'], o['ie'], o['ze']
        pu, pg, pr, pi, pz = o['pu'], o['pg'], o['pr'], o['pi'], o['pz']

        c = [u, g, r, i, z]
        cp = [pu, pg, pr, pi, pz]
        e = [ue, ge, re_, ie, ze]

        dm = [cp[b] - c[b] for b in range(5)]
        idx = 0

        # Model colors (7)
        for a in range(4):
            F[k][idx] = c[a] - c[a + 1]; idx += 1
        F[k][idx] = u - z; idx += 1
        F[k][idx] = u - r; idx += 1
        F[k][idx] = g - i; idx += 1

        # Delta mags (6)
        for b in range(5):
            F[k][idx] = dm[b]; idx += 1
        F[k][idx] = dm[0] - dm[4]; idx += 1

        # PSF colors (3)
        for a in range(2):
            F[k][idx] = cp[a] - cp[a + 1]; idx += 1
        F[k][idx] = pu - pz; idx += 1

        # Absolute mags (3)
        F[k][idx] = sum(c) / 5.0; idx += 1
        F[k][idx] = c[2]; idx += 1
        F[k][idx] = cp[2]; idx += 1

        # Delta stats (3)
        mean_dm = sum(dm) / 5.0
        var_dm = sum((x - mean_dm) ** 2 for x in dm) / 5.0
        F[k][idx] = mean_dm; idx += 1
        F[k][idx] = math.sqrt(max(var_dm, 0.0)); idx += 1
        F[k][idx] = dm[2] - dm[0]; idx += 1

        # SNR (5)
        for b in range(5):
            se = max(e[b], 1e-30)
            F[k][idx] = min(c[b] / se, 200.0); idx += 1

        # Error ratios (5)
        sum_e = sum(max(x, 1e-30) for x in e)
        for b in range(5):
            F[k][idx] = max(e[b], 1e-30) / sum_e; idx += 1

        # Color ratios (4) - normalize by total brightness
        mag_sum = sum(abs(c[b]) for b in range(5)) + 1e-30
        for a in range(4):
            F[k][idx] = (c[a] - c[a + 1]) / mag_sum; idx += 1

        # Additional discriminative features
        ug = u - g
        r_mag = c[2]

        # Interaction terms
        F[k][idx] = ug * r_mag; idx += 1
        F[k][idx] = ug / max(abs(r_mag), 1e-30); idx += 1

        # Non-linear transforms
        F[k][idx] = math.tanh(ug * 2.0); idx += 1
        F[k][idx] = ug * ug; idx += 1

        # --- New features to reach NF=56 ---

        # PSF-model color differences (4)
        for a in range(4):
            F[k][idx] = (cp[a] - cp[a + 1]) - (c[a] - c[a + 1]); idx += 1

        # Color normalized by total error
        err_sum = sum(max(e[b], 1e-30) for b in range(5))
        for a in range(4):
            F[k][idx] = (c[a] - c[a + 1]) / err_sum; idx += 1

        # PSF SNR (5)
        for b in range(5):
            spe = max([ue, ge, re_, ie, ze][b], 1e-30) if b < 5 else 1e-30
            psp = [pu, pg, pr, pi, pz]
            F[k][idx] = min(psp[b] / spe, 200.0); idx += 1

        # Cross-color interactions (4)
        ug_r = u - g - r
        F[k][idx] = ug * ug_r; idx += 1
        F[k][idx] = math.tanh(ug_r); idx += 1
        ri_mag = c[3]
        F[k][idx] = ug * ri_mag; idx += 1
        F[k][idx] = (u - g) / max(abs(u + z), 0.01); idx += 1

    return F


class Node:
    __slots__ = ('feat', 'thresh', 'left', 'right', 'val')

    def __init__(self):
        self.feat = -1
        self.thresh = 0.0
        self.left = None
        self.right = None
        self.val = 0.0


def _gini(y):
    n = len(y)
    if n == 0:
        return 0.0
    p = sum(y) / n
    return 1.0 - p * p - (1.0 - p) * (1.0 - p)


def _build_tree(X, y, depth, max_depth, min_samples, rng):
    node = Node()
    n = len(y)
    pos = sum(y)

    if depth >= max_depth or n < min_samples or pos == 0 or n - pos == 0:
        node.val = pos / n if n > 0 else 0.5
        return node

    nf = len(X[0])
    best_gain = 1e-9
    best_feat = -1
    best_thresh = 0.0

    feat_indices = list(range(nf))
    rng.shuffle(feat_indices)
    max_feats = max(4, int(math.sqrt(nf)))

    for fi in range(min(max_feats, nf)):
        feat = feat_indices[fi]

        vals = [X[j][feat] for j in range(n)]
        if len(vals) < 4:
            continue

        sorted_vals = sorted(vals)
        q1 = sorted_vals[len(vals) // 4]
        q2 = sorted_vals[len(vals) // 2]
        q3 = sorted_vals[3 * len(vals) // 4]

        for thresh in [q1, q2, q3]:
            left_y = []
            right_y = []
            for j in range(n):
                if X[j][feat] <= thresh:
                    left_y.append(y[j])
                else:
                    right_y.append(y[j])

            if len(left_y) < min_samples or len(right_y) < min_samples:
                continue

            g_parent = _gini(y)
            g_left = _gini(left_y)
            g_right = _gini(right_y)

            n_l, n_r = len(left_y), len(right_y)
            weighted_gini = (n_l * g_left + n_r * g_right) / n
            gain = g_parent - weighted_gini

            if gain > best_gain:
                best_gain = gain
                best_feat = feat
                best_thresh = thresh

    if best_feat == -1:
        node.val = pos / n if n > 0 else 0.5
        return node

    left_X, right_X, left_y, right_y = [], [], [], []
    for j in range(n):
        if X[j][best_feat] <= best_thresh:
            left_X.append(X[j])
            left_y.append(y[j])
        else:
            right_X.append(X[j])
            right_y.append(y[j])

    node.feat = best_feat
    node.thresh = best_thresh
    node.left = _build_tree(left_X, left_y, depth + 1, max_depth, min_samples, rng)
    node.right = _build_tree(right_X, right_y, depth + 1, max_depth, min_samples, rng)
    return node


def _predict_tree(node, x):
    if node.feat == -1:
        return node.val
    if x[node.feat] <= node.thresh:
        return _predict_tree(node.left, x)
    return _predict_tree(node.right, x)


def _boost(X, y, n_est, lr, max_depth, min_samples, rng):
    trees = []
    n = len(y)

    pos_count = sum(y)
    init_p = (pos_count + 1.0) / (n + 2.0)
    F = [math.log(init_p / (1.0 - init_p))] * n

    for _ in range(n_est):
        gradients = []
        for j in range(n):
            p = 1.0 / (1.0 + math.exp(-max(min(F[j], 500), -500)))
            g = y[j] - p
            gradients.append(g)

        tree = _build_tree(X, gradients, 0, max_depth, min_samples, rng)
        trees.append(tree)

        for j in range(n):
            F[j] += lr * _predict_tree(tree, X[j])

    return trees


def _predict_ens(trees, x, lr):
    total = 0.0
    for tree in trees:
        total += lr * _predict_tree(tree, x)
    p = 1.0 / (1.0 + math.exp(-max(min(total, 500), -500)))
    return p


def rank(train, test):
    Xtr = _featurize([o for o, _ in train])
    ytr = [int(l) for _, l in train]
    Xte = _featurize(test)

    n_tr = len(ytr)
    n_te = len(Xte)

    rng_main = random.Random(42)

    configs = [
        (220, 0.045, 6, 8),
        (270, 0.035, 7, 12),
    ]

    probs = [0.0] * n_te
    n_models = 0

    for n_est, lr, depth, min_samp in configs:
        try:
            rng = random.Random(rng_main.randint(0, 2**31))
            trees = _boost(Xtr, ytr, n_est, lr, depth, min_samp, rng)

            for k in range(n_te):
                probs[k] += _predict_ens(trees, Xte[k], lr)
            n_models += 1
        except Exception:
            pass

    if n_models == 0:
        scores = [(Xte[k][0], k) for k in range(n_te)]
        scores.sort()
        return [idx for _, idx in scores]

    probs = [p / n_models for p in probs]
    ranked = sorted(range(n_te), key=lambda k: -probs[k])
    return ranked
