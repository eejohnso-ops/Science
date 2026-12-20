import math
import random


def rank(train, test):
    def _prep_data(data):
        objs = []
        ys = []
        for obj, label in data:
            objs.append(obj)
            ys.append(label)
        return objs, ys
    
    train_objs, train_ys = _prep_data(train)
    
    # Fit Stellar Locus on training stars to create distance features
    # We use u-g and g-r as the primary color space for stellar locus
    star_ug = []
    star_gr = []
    for obj, label in train:
        if label == 0:
            ug = obj['u'] - obj['g']
            gr = obj['g'] - obj['r']
            # Filter out extreme outliers to stabilize fit
            if abs(ug) < 5 and abs(gr) < 5:
                star_ug.append(ug)
                star_gr.append(gr)
    
    # Simple linear regression for stellar locus: gr = m*ug + c
    n_stars = len(star_ug)
    if n_stars > 10:
        sum_x = sum(star_ug)
        sum_y = sum(star_gr)
        sum_xy = sum(x * y for x, y in zip(star_ug, star_gr))
        sum_xx = sum(x * x for x in star_ug)
        
        denom = n_stars * sum_xx - sum_x * sum_x
        if abs(denom) > 1e-6:
            m = (n_stars * sum_xy - sum_x * sum_y) / denom
            c = (sum_y - m * sum_x) / n_stars
        else:
            m, c = 0.5, 0.3 # Fallback typical stellar values
    else:
        m, c = 0.5, 0.3

    def _featurize(objs):
        n = len(objs)
        # 50 features
        F = [[0.0] * 50 for _ in range(n)]
        
        for k in range(n):
            o = objs[k]
            u, g, r, i, z = o['u'], o['g'], o['r'], o['i'], o['z']
            ue, ge, re_, ie, ze = o['ue'], o['ge'], o['re'], o['ie'], o['ze']
            pu, pg, pr, pi, pz = o['pu'], o['pg'], o['pr'], o['pi'], o['pz']

            c_mag = [u, g, r, i, z]
            cp_mag = [pu, pg, pr, pi, pz]
            e_mag = [ue, ge, re_, ie, ze]

            dm = [cp_mag[b] - c_mag[b] for b in range(5)]
            
            ug = u - g
            gr = g - r
            ri = r - i
            iz = i - z
            uz = u - z
            
            idx = 0
            F[k][idx] = ug; idx += 1
            F[k][idx] = gr; idx += 1
            F[k][idx] = ri; idx += 1
            F[k][idx] = iz; idx += 1
            F[k][idx] = uz; idx += 1
            
            for b in range(5):
                F[k][idx] = dm[b]; idx += 1
                
            mean_dm = sum(dm) / 5.0
            var_dm = sum((x - mean_dm) ** 2 for x in dm) / 5.0
            F[k][idx] = mean_dm; idx += 1
            F[k][idx] = math.sqrt(var_dm); idx += 1
            
            for b in range(5):
                inv_err = 1.0 / max(e_mag[b], 1e-3) if e_mag[b] > 0 else 0.0
                F[k][idx] = min(inv_err, 200.0); idx += 1
            
            F[k][idx] = r; idx += 1
            F[k][idx] = z; idx += 1
            F[k][idx] = i; idx += 1
            F[k][idx] = g; idx += 1
            F[k][idx] = u; idx += 1
            
            # Stellar Locus Distance Feature
            # Perpendicular distance from line gr = m*ug + c -> m*ug - gr + c = 0
            # Dist = |m*ug - gr + c| / sqrt(m^2 + 1)
            dist_star = abs(m * ug - gr + c) / math.sqrt(m*m + 1.0)
            F[k][idx] = dist_star; idx += 1
            
            # Signed distance (which side of the star line?)
            signed_dist = (m * ug - gr + c) / math.sqrt(m*m + 1.0)
            F[k][idx] = signed_dist; idx += 1
            
            # Interactions
            F[k][idx] = ug * gr; idx += 1
            F[k][idx] = ug * ri; idx += 1
            F[k][idx] = gr * ri; idx += 1
            
            # Ratios (careful with division)
            if abs(gr) > 0.05:
                F[k][idx] = ug / gr; idx += 1
            else:
                F[k][idx] = 0.0; idx += 1
                
            if abs(ug) > 0.05:
                F[k][idx] = gr / ug; idx += 1
            else:
                F[k][idx] = 0.0; idx += 1

            # Color curvature
            F[k][idx] = (u - g) - (g - r); idx += 1
            
            while idx < 50:
                F[k][idx] = 0.0
                idx += 1
                
        return F

    Xtr = _featurize([o for o, _ in train])
    ytr = [int(l) for _, l in train]
    Xte = _featurize(test)

    n_tr = len(ytr)
    n_te = len(Xte)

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
        neg = n - pos

        if depth >= max_depth or n < min_samples or pos == 0 or neg == 0:
            node.val = pos / n if n > 0 else 0.0
            return node

        best_gain = 0.0
        best_feat = -1
        best_thresh = 0.0
        
        p_parent = pos / n
        g_parent = 1.0 - p_parent * p_parent - (1.0 - p_parent) * (1.0 - p_parent)

        feat_indices = list(range(len(X[0])))
        rng.shuffle(feat_indices)
        max_feats = min(25, int(math.sqrt(len(feat_indices)))) 

        for fi in range(min(max_feats, len(feat_indices))):
            feat = feat_indices[fi]
            
            vals = [row[feat] for row in X]
            sorted_vals = sorted(vals)
            n_vals = len(sorted_vals)
            
            if n_vals < 2:
                continue
                
            candidates = []
            for q in [0.1, 0.3, 0.5, 0.7, 0.9]:
                idx_cand = int(q * (n_vals - 1))
                if 0 <= idx_cand < n_vals:
                    candidates.append(sorted_vals[idx_cand])
            
            for _ in range(8): # More random splits
                r_idx = rng.randint(0, n_vals - 1)
                candidates.append(sorted_vals[r_idx])
                
            unique_candidates = []
            seen = set()
            for c_val in candidates:
                if c_val not in seen:
                    seen.add(c_val)
                    unique_candidates.append(c_val)

            for thresh in unique_candidates:
                left_pos = 0
                right_pos = 0
                left_n = 0
                right_n = 0
                
                for j in range(n):
                    if X[j][feat] <= thresh:
                        left_n += 1
                        left_pos += y[j]
                    else:
                        right_n += 1
                        right_pos += y[j]

                if left_n < min_samples or right_n < min_samples:
                    continue

                p_l = left_pos / left_n
                g_left = 1.0 - p_l * p_l - (1.0 - p_l) * (1.0 - p_l)
                
                p_r = right_pos / right_n
                g_right = 1.0 - p_r * p_r - (1.0 - p_r) * (1.0 - p_r)

                weighted_gini = (left_n * g_left + right_n * g_right) / n
                gain = g_parent - weighted_gini

                if gain > best_gain:
                    best_gain = gain
                    best_feat = feat
                    best_thresh = thresh

        if best_feat == -1 or best_gain < 1e-9:
            node.val = pos / n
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

    def _gradient_boost(X, y, n_estimators, learning_rate, max_depth, min_samples, rng):
        trees = []
        n = len(y)

        pos_count = sum(y)
        init_p = (pos_count + 1.0) / (n + 2.0)
        F = [math.log(init_p / (1.0 - init_p))] * n

        for _ in range(n_estimators):
            gradients = []
            for j in range(n):
                p = 1.0 / (1.0 + math.exp(-F[j]))
                g = y[j] - p
                gradients.append(g)

            tree = _build_tree(X, gradients, 0, max_depth, min_samples, rng)
            trees.append(tree)

            for j in range(n):
                pred = _predict_tree(tree, X[j])
                F[j] += learning_rate * pred

        return trees

    def _predict_ensemble(trees, x, learning_rate):
        total = 0.0
        for tree in trees:
            total += learning_rate * _predict_tree(tree, x)
        p = 1.0 / (1.0 + math.exp(-total))
        return p

    rng_main = random.Random(42)

    probs = [0.0] * n_te
    n_models = 0

    # Tuned configurations for better generalization and precision
    configs = [
        (100, 0.05, 6, 10), # Deeper, slower LR
        (80, 0.08, 5, 15),
        (120, 0.04, 7, 20),
        (60, 0.1, 4, 10),
    ]

    for sub_frac in [0.8, 1.0]:
        for n_est, lr, depth, min_samp in configs:
            if sub_frac < 1.0:
                indices = list(range(n_tr))
                rng_main.shuffle(indices)
                n_sub = int(n_tr * sub_frac)
                idx = sorted(indices[:n_sub])
                Xs = [Xtr[i] for i in idx]
                ys = [ytr[i] for i in idx]
            else:
                Xs, ys = Xtr, ytr

            try:
                rng = random.Random(rng_main.randint(0, 2**31))
                trees = _gradient_boost(Xs, ys, n_est, lr, depth, min_samp, rng)

                for k in range(n_te):
                    probs[k] += _predict_ensemble(trees, Xte[k], lr)
                n_models += 1
            except Exception:
                pass

    if n_models == 0:
        scores = []
        for k in range(n_te):
            dm_mean = sum(Xte[k][5:10]) / 5.0
            scores.append((dm_mean, k))
        scores.sort(reverse=True)
        return [idx for _, idx in scores]

    probs = [p / n_models for p in probs]

    ranked = sorted(range(n_te), key=lambda k: -probs[k])
    return ranked
