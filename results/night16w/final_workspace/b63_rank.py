import math
import random


def _featurize(objs):
    n = len(objs)
    NF = 82
    F = [[0.0] * NF for _ in range(n)]
    for k in range(n):
        o = objs[k]
        u, g, r, i, z = o['u'], o['g'], o['r'], o['i'], o['z']
        ue, ge, re_, ie, ze = o['ue'], o['ge'], o['re'], o['ie'], o['ze']
        pu, pg, pr, pi, pz = o['pu'], o['pg'], o['pr'], o['pi'], o['pz']

        mags = [u, g, r, i, z]
        pmags = [pu, pg, pr, pi, pz]
        errs = [ue, ge, re_, ie, ze]
        for b in range(5):
            if abs(mags[b]) > 30.0 or math.isnan(mags[b]):
                mags[b] = 20.0
            if abs(pmags[b]) > 30.0 or math.isnan(pmags[b]):
                pmags[b] = 20.0
            if errs[b] <= 0 or math.isnan(errs[b]):
                errs[b] = 0.1

        u, g, r, i, z = mags
        pu, pg, pr, pi, pz = pmags
        ue, ge, re_, ie, ze = errs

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

        # Color ratios (4)
        mag_sum = sum(abs(c[b]) for b in range(5)) + 1e-30
        for a in range(4):
            F[k][idx] = (c[a] - c[a + 1]) / mag_sum; idx += 1

        # Interaction terms (4)
        ug = u - g
        r_mag = c[2]
        F[k][idx] = ug * r_mag; idx += 1
        F[k][idx] = ug / max(abs(r_mag), 1e-30); idx += 1
        F[k][idx] = math.tanh(ug * 2.0); idx += 1
        F[k][idx] = ug * ug; idx += 1

        # Additional colors (4)
        F[k][idx] = g - r; idx += 1
        F[k][idx] = i - z; idx += 1
        F[k][idx] = (u - g) / max(abs(g - r), 0.01); idx += 1
        F[k][idx] = (g - r) * (r - i); idx += 1

        # PSF-model delta interactions (4)
        F[k][idx] = dm[0] * dm[2]; idx += 1
        F[k][idx] = dm[1] * dm[3]; idx += 1
        F[k][idx] = dm[0] - dm[2]; idx += 1
        F[k][idx] = dm[1] - dm[3]; idx += 1

        # More PSF delta (4)
        F[k][idx] = dm[4]; idx += 1
        F[k][idx] = dm[0] + dm[4]; idx += 1
        F[k][idx] = abs(dm[0]); idx += 1
        F[k][idx] = math.sqrt(max(mean_dm ** 2 + var_dm, 0.0)); idx += 1

        # PSF-model color differences (5)
        for b in range(5):
            if idx < NF:
                F[k][idx] = dm[b] * (c[b % 4] - c[(b + 1) % 4]); idx += 1

        # Additional discriminative (4)
        if idx < NF:
            F[k][idx] = (u - g) ** 2 + (g - r) ** 2; idx += 1
        if idx < NF:
            F[k][idx] = max(c) - min(c); idx += 1
        if idx < NF:
            F[k][idx] = c[0] / max(sum(e), 1e-30); idx += 1
        if idx < NF:
            F[k][idx] = (dm[0] - dm[2]) ** 2; idx += 1

        # PSF color differences (4)
        for b in range(4):
            if idx < NF:
                F[k][idx] = cp[b] - cp[b + 1]; idx += 1

        # Delta sums/products (2)
        if idx < NF:
            F[k][idx] = sum(dm); idx += 1
        if idx < NF:
            F[k][idx] = dm[0] * dm[4]; idx += 1

        # PSF error ratios (2)
        pue, pge, pre, pie, pze = o['pue'], o['pge'], o['pre'], o['pie'], o['pze']
        sum_pe = sum(max(x, 1e-30) for x in [pue, pge, pre, pie, pze])
        if idx < NF:
            F[k][idx] = max(pue, 1e-30) / sum_pe; idx += 1
        if idx < NF:
            F[k][idx] = max(pge, 1e-30) / sum_pe; idx += 1

        # More interactions (2)
        if idx < NF:
            F[k][idx] = (u - g) * (r - i); idx += 1
        if idx < NF:
            F[k][idx] = math.tanh((g - r) * 3.0); idx += 1

        # More PSF delta (2)
        if idx < NF:
            F[k][idx] = dm[2] - dm[4]; idx += 1
        if idx < NF:
            F[k][idx] = dm[1] * dm[4]; idx += 1

    return F


def _gini_from_counts(n, pos):
    if n == 0:
        return 0.0
    p = pos / n
    return 1.0 - p * p - (1.0 - p) * (1.0 - p)


class Node:
    __slots__ = ('feat', 'thresh', 'left', 'right', 'val')

    def __init__(self):
        self.feat = -1
        self.thresh = 0.0
        self.left = None
        self.right = None
        self.val = 0.0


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

    g_parent = _gini_from_counts(n, pos)

    for fi in range(min(max_feats, nf)):
        feat = feat_indices[fi]

        pairs = [(X[j][feat], y[j]) for j in range(n)]
        pairs.sort()

        cum_pos = [0.0] * (n + 1)
        for i in range(n):
            cum_pos[i + 1] = cum_pos[i] + pairs[i][1]

        num_thresholds = 9
        for ti in range(num_thresholds):
            qpos = int((ti + 1) * n / (num_thresholds + 1))
            if qpos < min_samples or qpos >= n - min_samples:
                continue

            thresh = pairs[qpos][0]
            if qpos > 0 and pairs[qpos][0] == pairs[qpos - 1][0]:
                continue

            left_n = qpos
            right_n = n - qpos
            left_pos = cum_pos[left_n]
            right_pos = pos - left_pos

            g_left = _gini_from_counts(left_n, left_pos)
            g_right = _gini_from_counts(right_n, right_pos)

            weighted_gini = (left_n * g_left + right_n * g_right) / n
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

    # Two configs proven within CPU budget (380+320 trees total)
    configs = [
        (380, 0.036, 6, 8),
        (320, 0.045, 7, 10),
    ]

    # Get predictions on both train and test
    train_probs = [0.0] * n_tr
    test_probs = [0.0] * n_te
    n_models = 0

    for n_est, lr, depth, min_samp in configs:
        try:
            rng = random.Random(rng_main.randint(0, 2**31))
            trees = _boost(Xtr, ytr, n_est, lr, depth, min_samp, rng)

            # Predict on training set for calibration
            for k in range(n_tr):
                train_probs[k] += _predict_ens(trees, Xtr[k], lr)
            
            # Predict on test set
            for k in range(n_te):
                test_probs[k] += _predict_ens(trees, Xte[k], lr)
            n_models += 1
        except Exception:
            pass

    if n_models == 0:
        scores = [(Xte[k][0], k) for k in range(n_te)]
        scores.sort()
        return [idx for _, idx in scores]

    train_probs = [p / n_models for p in train_probs]
    test_probs = [p / n_models for p in test_probs]

    # Isotonic regression calibration using training predictions
    # Sort by predicted probability and compute empirical positive rate
    sorted_train = sorted(range(n_tr), key=lambda k: train_probs[k])
    
    # Compute cumulative statistics for calibration
    n_bins = 50
    bin_size = n_tr // n_bins
    
    # Store (probability_threshold, empirical_positive_rate) pairs
    calibration_points = []
    
    for i in range(0, n_tr - bin_size + 1, bin_size):
        bin_indices = sorted_train[i:i + bin_size]
        avg_prob = sum(train_probs[k] for k in bin_indices) / len(bin_indices)
        pos_rate = sum(ytr[k] for k in bin_indices) / len(bin_indices)
        calibration_points.append((avg_prob, pos_rate))
    
    # Add boundary points
    if calibration_points:
        calibration_points.insert(0, (0.0, 0.0))
        calibration_points.append((1.0, 1.0))
    
    # Apply isotonic regression (simple interpolation for now)
    calibrated_test_probs = [0.0] * n_te
    
    for k in range(n_te):
        p = test_probs[k]
        
        # Find surrounding calibration points
        left_idx = 0
        right_idx = len(calibration_points) - 1
        
        for i in range(len(calibration_points) - 1):
            if calibration_points[i][0] <= p <= calibration_points[i + 1][0]:
                left_idx = i
                right_idx = i + 1
                break
        
        # Linear interpolation
        if left_idx == right_idx:
            calibrated_test_probs[k] = calibration_points[left_idx][1]
        else:
            x1, y1 = calibration_points[left_idx]
            x2, y2 = calibration_points[right_idx]
            
            if x2 > x1:
                t = (p - x1) / (x2 - x1)
                calibrated_test_probs[k] = y1 + t * (y2 - y1)
            else:
                calibrated_test_probs[k] = y1
    
    ranked = sorted(range(n_te), key=lambda k: -calibrated_test_probs[k])
    return ranked
