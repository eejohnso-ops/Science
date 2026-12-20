import math
import random


def _featurize(objs):
    n = len(objs)
    NF = 62
    F = [[0.0] * NF for _ in range(n)]
    for k in range(n):
        o = objs[k]
        u, g, r, i, z = o['u'], o['g'], o['r'], o['i'], o['z']
        ue, ge, re_, ie, ze = o['ue'], o['ge'], o['re'], o['ie'], o['ze']
        pu, pg, pr, pi, pz = o['pu'], o['pg'], o['pr'], o['pi'], o['pz']
        pue, pge, pre, pie, pze = o['pue'], o['pge'], o['pre'], o['pie'], o['pze']

        c = [u, g, r, i, z]
        cp = [pu, pg, pr, pi, pz]
        e = [ue, ge, re_, ie, ze]
        ep = [pue, pge, pre, pie, pze]

        dm = [cp[b] - c[b] for b in range(5)]
        dmp = [ep[b] - e[b] for b in range(5)]
        idx = 0

        # Model colors (7)
        for a in range(4):
            F[k][idx] = c[a] - c[a + 1]; idx += 1
        F[k][idx] = u - z; idx += 1
        F[k][idx] = u - r; idx += 1
        F[k][idx] = g - i; idx += 1

        # Delta mags model-PSF (6)
        for b in range(5):
            F[k][idx] = dm[b]; idx += 1
        F[k][idx] = dm[0] - dm[4]; idx += 1

        # PSF delta mags (5)
        for b in range(5):
            F[k][idx] = dmp[b]; idx += 1

        # PSF colors (3)
        for a in range(2):
            F[k][idx] = cp[a] - cp[a + 1]; idx += 1
        F[k][idx] = pu - pz; idx += 1

        # Absolute mags (3)
        F[k][idx] = sum(c) / 5.0; idx += 1
        F[k][idx] = c[2]; idx += 1
        F[k][idx] = cp[2]; idx += 1

        # Delta stats model-PSF (3)
        mean_dm = sum(dm) / 5.0
        var_dm = sum((x - mean_dm) ** 2 for x in dm) / 5.0
        F[k][idx] = mean_dm; idx += 1
        F[k][idx] = math.sqrt(max(var_dm, 0.0)); idx += 1
        F[k][idx] = dm[2] - dm[0]; idx += 1

        # Delta stats PSF (3)
        mean_dmp = sum(dmp) / 5.0
        var_dmp = sum((x - mean_dmp) ** 2 for x in dmp) / 5.0
        F[k][idx] = mean_dmp; idx += 1
        F[k][idx] = math.sqrt(max(var_dmp, 0.0)); idx += 1
        F[k][idx] = dmp[2] - dmp[0]; idx += 1

        # SNR model (5)
        for b in range(5):
            se = max(e[b], 1e-30)
            F[k][idx] = min(c[b] / se, 200.0); idx += 1

        # Error ratios model (5)
        sum_e = sum(max(x, 1e-30) for x in e)
        for b in range(5):
            F[k][idx] = max(e[b], 1e-30) / sum_e; idx += 1

        # Color ratios (4)
        mag_sum = sum(abs(c[b]) for b in range(5)) + 1e-30
        for a in range(4):
            F[k][idx] = (c[a] - c[a + 1]) / mag_sum; idx += 1

        # Interactions (4)
        ug = u - g
        r_mag = c[2]
        F[k][idx] = ug * r_mag; idx += 1
        F[k][idx] = ug / max(abs(r_mag), 1e-30); idx += 1
        F[k][idx] = math.tanh(ug * 2.0); idx += 1
        F[k][idx] = ug * ug; idx += 1

        # PSF SNR (5)
        for b in range(5):
            spe = max(ep[b], 1e-30)
            F[k][idx] = min(cp[b] / spe, 200.0); idx += 1

        # PSF error ratios (5)
        sum_ep = sum(max(x, 1e-30) for x in ep)
        for b in range(5):
            F[k][idx] = max(ep[b], 1e-30) / sum_ep; idx += 1

        # Model-PSF color differences (4)
        for a in range(4):
            F[k][idx] = (c[a] - c[a + 1]) - (cp[a] - cp[a + 1]); idx += 1

    return F


class Node:
    __slots__ = ('feat', 'thresh', 'left', 'right', 'val')

    def __init__(self):
        self.feat = -1
        self.thresh = 0.0
        self.left = None
        self.right = None
        self.val = 0.0


def _build(X, grad, hess, depth, max_depth, min_samples, rng, lam):
    node = Node()
    n = len(grad)
    sum_g = sum(grad)
    sum_h = sum(hess)

    if depth >= max_depth or n < 2 * min_samples or abs(sum_g) < 1e-7:
        node.val = -sum_g / (sum_h + lam)
        return node

    nf = len(X[0])
    feat_indices = list(range(nf))
    rng.shuffle(feat_indices)
    max_feats = max(4, int(math.sqrt(nf)))

    best_gain = 1e-7
    best_feat = -1
    best_thresh = 0.0

    for fi in range(min(max_feats, nf)):
        feat = feat_indices[fi]
        col = [X[j][feat] for j in range(n)]
        order = sorted(range(n), key=lambda j: col[j])
        sv = [col[j] for j in order]
        ln = len(sv)

        seen = set()
        thresholds = []
        for q in [0.1, 0.3, 0.5, 0.7, 0.9]:
            qi = min(int(q * ln), ln - 2)
            t = (sv[qi] + sv[qi + 1]) / 2.0
            if t not in seen:
                seen.add(t)
                thresholds.append(t)

        sg_l, sh_l, cnt_l = 0.0, 0.0, 0
        for ci in range(ln):
            j = order[ci]
            sg_l += grad[j]
            sh_l += hess[j]
            cnt_l += 1
            if cnt_l < min_samples:
                continue
            nr = n - cnt_l
            if nr < min_samples:
                break

            sg_r = sum_g - sg_l
            sh_r = sum_h - sh_l

            gl = sg_l * sg_l / (sh_l + lam)
            gr = sg_r * sg_r / (sh_r + lam)
            gain = gl + gr

            if gain > best_gain:
                best_gain = gain
                best_feat = feat
                best_thresh = sv[ci]

    if best_feat == -1:
        node.val = -sum_g / (sum_h + lam)
        return node

    lx, ly, lh, rx, ry, rh = [], [], [], [], [], []
    for j in range(n):
        if X[j][best_feat] <= best_thresh:
            lx.append(X[j]); ly.append(grad[j]); lh.append(hess[j])
        else:
            rx.append(X[j]); ry.append(grad[j]); rh.append(hess[j])

    node.feat = best_feat
    node.thresh = best_thresh
    node.left = _build(lx, ly, lh, depth + 1, max_depth, min_samples, rng, lam)
    node.right = _build(rx, ry, rh, depth + 1, max_depth, min_samples, rng, lam)
    return node


def _predict_tree(node, x):
    while True:
        if node.feat == -1:
            return node.val
        if x[node.feat] <= node.thresh:
            node = node.left
        else:
            node = node.right


def _boost(X, y, n_est, lr, max_depth, min_samples, rng):
    trees = []
    n = len(y)

    pos_count = sum(y)
    init_p = (pos_count + 1.0) / (n + 2.0)
    Fm = [math.log(init_p / (1.0 - init_p))] * n

    lam = 1.0

    for _ in range(n_est):
        grad = []
        hess = []
        for j in range(n):
            fm = Fm[j]
            if fm > 500: fm = 500
            elif fm < -500: fm = -500
            p = 1.0 / (1.0 + math.exp(-fm))
            grad.append(y[j] - p)
            hess.append(max(p * (1.0 - p), 1e-6))

        tree = _build(X, grad, hess, 0, max_depth, min_samples, rng, lam)
        trees.append(tree)

        for j in range(n):
            Fm[j] += lr * _predict_tree(tree, X[j])

    return trees


def _predict_ens(trees, x, lr):
    total = 0.0
    for tree in trees:
        total += lr * _predict_tree(tree, x)
    if total > 500: total = 500
    elif total < -500: total = -500
    return 1.0 / (1.0 + math.exp(-total))


def rank(train, test):
    Xtr = _featurize([o for o, _ in train])
    ytr = [int(l) for _, l in train]
    Xte = _featurize(test)

    n_tr = len(ytr)
    n_te = len(Xte)

    configs = [
        (200, 0.05, 6, 8),
        (250, 0.04, 7, 12),
        (180, 0.06, 5, 10),
    ]

    n_models = len(configs)
    raw_scores = [[0.0] * n_te for _ in range(n_models)]

    for mi, (n_est, lr, depth, min_samp) in enumerate(configs):
        rng = random.Random(42 + mi * 1000)
        trees = _boost(Xtr, ytr, n_est, lr, depth, min_samp, rng)
        for k in range(n_te):
            raw_scores[mi][k] = _predict_ens(trees, Xte[k], lr)

    avg_score = [0.0] * n_te
    for mi in range(n_models):
        indices = list(range(n_te))
        scores = raw_scores[mi]
        indices.sort(key=lambda k: -scores[k])
        rank_map = [0.0] * n_te
        for r, k in enumerate(indices):
            rank_map[k] = r / max(n_te - 1, 1)
        for k in range(n_te):
            avg_score[k] += rank_map[k]

    avg_score = [s / n_models for s in avg_score]
    ranked = sorted(range(n_te), key=lambda k: -avg_score[k])
    return ranked
