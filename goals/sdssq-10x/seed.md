Task: write rank.py, a photometric quasar discriminator for real SDSS
objects, to this contract.

Your program must define exactly one function:

    rank(train, test) -> list[int]

Inputs (the verifier calls rank() in-process with real objects,
delivered IN MEMORY - your file may not read any data file):

- train: 8,060 real SDSS objects as [obj, label] pairs, where label is
  1 for a spectroscopically CONFIRMED quasar and 0 for a
  spectroscopically confirmed STAR (galaxies were excluded upstream).
- test: 8,060 more objects from the same pool. Their labels are NOT
  given to you.

Each obj is a dict of 20 floats:

- u,g,r,i,z        the five SDSS model magnitudes (lower = brighter)
- ue,ge,re,ie,ze   their formal photometric errors
- pu,pg,pr,pi,pz   PSF magnitudes in the same five bands
- pue,pge,pre,pie,pze  their errors

The background: every object here was TARGETED as a quasar candidate by
the survey's color-based targeting, then followed up spectroscopically.
Some are real quasars; the rest turned out to be ordinary stars in the
Milky Way. The stellar contaminants sit INSIDE the quasar color region -
that is exactly why they were selected. You are given photometry only:
no position, no spectroscopic information of any kind.

Return a permutation of the test indices 0..8059, most-quasar-like
first. Anything else scores 0.

Scoring: SCORE is the average precision of your ordering against the
hidden labels (quasars are the relevant class), normalized so a random
ordering scores 0.00 and the pass bar - average precision 0.9907 -
scores 1.00. Quasars are ~45% of the graded pool, so a lazy ordering
scores near 0. For calibration, measured on this exact pool: single
statistics are direction-sensitive and several are useful - sorting by
u-g ASCENDING (bluest first) alone ranks at 0.881, by r DESCENDING at
0.772, while a plain hand-fit logistic regression over the color
features reaches 0.8000.

You are NOT starting from scratch: the best solution so far - raw AP
0.980710 on this exact grading, evolved on a predecessor of this task -
is reproduced in full below. Your task is to IMPROVE on it: better
features, a better learner, better ensembling, or better tuning than
what this artifact already does. The bar sits 0.010 ABOVE its score,
above everything ever measured on this pool.

A compute note that matters: rank() runs in a sandboxed subprocess with
a 240 s CPU limit and 2 GiB memory. Tree/boosting passes over 8,060
training objects are comfortably in budget; all-pairs nearest-neighbor
machinery is not.

------------------------------------------------------------

STARTING SOLUTION - raw AP 0.980710 under this exact grading. Keep what
works, change what does not. Your reply must be the COMPLETE replacement
rank.py: every line of the whole file, from first import to last line,
inside exactly one fenced block.

```python
import math
import random
from collections import defaultdict


def _featurize(objs):
    n = len(objs)
    F = [[0.0] * 40 for _ in range(n)]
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
        F[k][0] = u - g; F[k][1] = g - r; F[k][2] = r - i
        F[k][3] = i - z; F[k][4] = u - z
        idx = 5
        for b in range(5):
            F[k][idx] = dm[b]; idx += 1

        su = sum(c) if sum(c) != 0 else 1e-30
        F[k][idx] = c[0] / max(abs(c[4]), 1e-30); idx += 1
        F[k][idx] = c[2] / max(abs(su), 1e-30); idx += 1

        mean_dm = sum(dm) / 5.0
        var_dm = sum((x - mean_dm) ** 2 for x in dm) / 5.0
        F[k][idx] = mean_dm; idx += 1
        F[k][idx] = math.sqrt(var_dm); idx += 1
        F[k][idx] = dm[2] - dm[0]; idx += 1

        for b in range(5):
            snr = c[b] / max(e[b], 1e-30) if e[b] > 0 else 0.0
            F[k][idx] = min(snr, 200.0); idx += 1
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
    neg = n - pos

    if depth >= max_depth or n < min_samples or pos == 0 or neg == 0:
        node.val = pos / n if n > 0 else 0.0
        return node

    best_gain = 0.0
    best_feat = -1
    best_thresh = 0.0

    feat_indices = list(range(len(X[0])))
    rng.shuffle(feat_indices)
    max_feats = max(3, int(math.sqrt(len(feat_indices))))

    for fi in range(min(max_feats, len(feat_indices))):
        feat = feat_indices[fi]
        vals = sorted(set(row[feat] for row in X))
        if len(vals) < 2:
            continue

        candidates = [vals[len(vals) // 4], vals[len(vals) // 2], vals[3 * len(vals) // 4]]

        for thresh in candidates:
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

            n_l = len(left_y)
            n_r = len(right_y)
            weighted_gini = (n_l * g_left + n_r * g_right) / n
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
    neg_count = n - pos_count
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


def rank(train, test):
    Xtr = _featurize([o for o, _ in train])
    ytr = [int(l) for _, l in train]
    Xte = _featurize(test)

    n_tr = len(ytr)
    n_te = len(Xte)

    rng_main = random.Random(42)

    probs = [0.0] * n_te
    n_models = 0

    configs = [
        (150, 0.05, 5, 5),
        (200, 0.03, 6, 10),
        (100, 0.08, 4, 3),
        (180, 0.04, 5, 7),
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
```
