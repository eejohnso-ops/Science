import math
import random


def _featurize(objs):
    n = len(objs)
    features = []
    
    for k in range(n):
        o = objs[k]
        u, g, r, i, z = o['u'], o['g'], o['r'], o['i'], o['z']
        ue, ge, re_, ie, ze = o['ue'], o['ge'], o['re'], o['ie'], o['ze']
        pu, pg, pr, pi, pz = o['pu'], o['pg'], o['pr'], o['pi'], o['pz']

        c = [u, g, r, i, z]
        cp = [pu, pg, pr, pi, pz]
        e = [ue, ge, re_, ie, ze]
        
        dm = [cp[b] - c[b] for b in range(5)]

        # Model colors (7)
        ug = u - g; gr = g - r; ri = r - i; iz = i - z
        features.append(ug)
        features.append(gr)
        features.append(ri)
        features.append(iz)
        features.append(u - z)
        features.append(u - r)
        features.append(g - i)

        # Delta mags (6)
        for b in range(5):
            features.append(dm[b])
        features.append(dm[0] - dm[4])

        # PSF colors (3)
        pug = pu - pg; pgr = pg - pr
        features.append(pug)
        features.append(pgr)
        features.append(pu - pz)
        
        # Extra PSF colors (2)
        features.append(pg - pi)
        features.append(pr - pz)

        # Absolute mags (3)
        mean_mag = sum(c) / 5.0
        features.append(mean_mag)
        features.append(c[2])
        features.append(cp[2])

        # Delta stats (4)
        mean_dm = sum(dm) / 5.0
        var_dm = sum((x - mean_dm) ** 2 for x in dm) / 5.0
        features.append(mean_dm)
        features.append(math.sqrt(max(var_dm, 0.0)))
        features.append(dm[2] - dm[0])
        
        # Delta variance/mean ratio proxy for spread (1)
        if abs(mean_dm) > 1e-30:
            features.append(var_dm / mean_dm)
        else:
            features.append(0.0)

        # SNR (5)
        for b in range(5):
            se = max(e[b], 1e-30)
            features.append(min(c[b] / se, 200.0))
            
        # Total SNR proxy (1)
        total_sn = 0.0
        for b in range(5):
             se = max(e[b], 1e-30)
             if c[b] > 0:
                 total_sn += (c[b]/se)**2
        features.append(math.sqrt(total_sn))

        # Error ratios (5)
        sum_e = sum(max(x, 1e-30) for x in e)
        for b in range(5):
            features.append(max(e[b], 1e-30) / sum_e)
            
        # Error magnitudes relative to brightness (5)
        mag_sum_abs = sum(abs(x) for x in c) + 1e-30
        for b in range(5):
            features.append(e[b] / (abs(c[b]) + 1.0))

        # Color ratios (4) - normalize by total brightness
        mag_sum = sum(abs(c[b]) for b in range(5)) + 1e-30
        for a in range(4):
            features.append((c[a] - c[a + 1]) / mag_sum)

        # Interaction terms based on key discriminators (2)
        features.append(ug * r)
        features.append(ug / max(abs(r), 1e-30))
        
        # Non-linear transforms of key colors (5)
        features.append(math.tanh(ug * 2.0))
        features.append(ug * ug)
        
        features.append(gr * gr)
        features.append(ri * ri)
        features.append(iz * iz)
        
        # Combined color indices often used in quasar selection (2)
        features.append((u - g) - 2.0 * (g - r))
        features.append((g - r) - 1.5 * (r - i))
        
        # Brightness normalized colors again with different denominator (2)
        denom_r = abs(r) + 1e-30
        features.append(ug / denom_r)
        features.append(gr / denom_r)

        # New features to help separate stars from QSOs in the color region
        
        # Ratio of colors which might help with specific stellar loci (2)
        features.append(gr / (ug + 1e-30))
        features.append(ri / (gr + 1e-30))
        
        # Delta mag interactions (2)
        dm_r = dm[2]
        dm_g = dm[1]
        features.append(dm_r - dm_g)
        features.append(dm_r * gr)
        
        # Magnitude differences between PSF and Model for specific bands (2)
        features.append(pu - pr)
        features.append(pg - pi)
        
        # Color spread measures (1)
        colors_model = [ug, gr, ri, iz]
        mean_col = sum(colors_model) / 4.0
        var_col = sum((x - mean_col)**2 for x in colors_model) / 4.0
        features.append(math.sqrt(max(var_col, 0.0)))
        
        # More interactions (2)
        features.append(ug * gr)
        features.append(gr * ri)
        
        # Ratios of deltas (1)
        if abs(dm[0]) > 1e-30:
            features.append(dm[2] / dm[0])
        else:
            features.append(0.0)
            
        # Normalized colors by z-band (often used in selection) (2)
        denom_z = abs(z) + 1e-30
        features.append(ug / denom_z)
        features.append(gr / denom_z)
        
        # Total magnitude sum (1)
        features.append(sum(c))
        
        # PSF delta mean (1)
        dm_psf = [cp[b] - c[b] for b in range(5)]
        mean_dm_psf = sum(dm_psf) / 5.0
        var_dm_psf = sum((x - mean_dm_psf)**2 for x in dm_psf) / 5.0
        features.append(math.sqrt(max(var_dm_psf, 0.0)))

        # Additional features specifically targeting the star/QSO separation boundary
        
        # Distance from origin in color space? (1)
        features.append(ug + gr + ri + iz)
        
        # Product of blue and red colors (1)
        features.append((u - g) * (i - z))
        
        # Ratio of PSF to Model brightness in r-band (1)
        if abs(c[2]) > 1e-30:
            features.append(cp[2] / c[2])
        else:
            features.append(1.0)
            
        # Error weighted color variance (1)
        err_w_col_var = 0.0
        total_err_sq = sum(x*x for x in e) + 1e-30
        for b in range(4):
            col_diff = c[b] - c[b+1]
            err_diff_sq = e[b]*e[b] + e[b+1]*e[b+1]
            if err_diff_sq > 1e-30:
                err_w_col_var += (col_diff*col_diff) / err_diff_sq
        features.append(err_w_col_var)
        
        # Stronger non-linear interactions for gr and ug (4)
        features.append(math.tanh(gr * 1.5))
        features.append(gr * gr * gr)
        features.append(abs(gr) * abs(ug))
        features.append(ug / (gr + 1e-30))

        # New features: Color Curvature and Ratios
        
        # Curvature in color sequence: difference between adjacent colors (3)
        features.append(gr - ug)
        features.append(ri - gr)
        features.append(iz - ri)
        
        # Ratios of adjacent colors (careful with division by zero) (3)
        eps = 1e-6
        if abs(ug) > eps:
            features.append(gr / ug)
        else:
            features.append(0.0)
            
        if abs(gr) > eps:
            features.append(ri / gr)
        else:
            features.append(0.0)
            
        if abs(ri) > eps:
            features.append(iz / ri)
        else:
            features.append(0.0)

        # Interactions with Delta Mags and Colors (3)
        features.append(dm[2] * gr)
        features.append(dm[2] * ug)
        features.append(dm[0] * gr)
        
        # Squared Delta Mags (5)
        for b in range(5):
            features.append(dm[b] * dm[b])

    NF = len(features) // n if n > 0 else 0
    F = []
    for k in range(n):
        start = k * NF
        F.append(features[start:start+NF])
        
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
    
    # Configs tuned for performance within CPU limits
    configs = [
        (350, 0.045, 6, 8),
        (300, 0.04, 7, 10),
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
