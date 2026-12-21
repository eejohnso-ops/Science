Task: write rank.py, a photometric quasar discriminator for real SDSS
objects, to this contract.

Your program must define exactly one function:

    rank(train, test) -> list[int]

Inputs (the verifier calls rank() in-process with real objects,
delivered IN MEMORY - your file may not read any data file):

- train: 8,060 real SDSS objects as [obj, label] pairs, where label is
  1 for a spectroscopically CONFIRMED quasar and 0 for a spectroscopically
  confirmed STAR (galaxies were excluded upstream).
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
ordering scores 0.00 and the pass bar - average precision 0.9930 -
scores 1.00. Quasars are ~45% of the graded pool, so a lazy ordering
scores near 0. For calibration, measured on this exact pool: single
statistics are direction-sensitive and several are useful - sorting by
u-g ASCENDING (bluest first) alone ranks at 0.881, by r DESCENDING at
0.772, while a plain hand-fit logistic regression over the color
features reaches 0.8000.

THE DISCLOSED RECIPE. The search that produced the artifact below won
with a specific mechanism; you are told it outright so you can improve
on it rather than rediscover it:

- A large engineered feature table (~45-60 columns) built from the 20
  raw fields: adjacent model colors plus u-z, u-r, g-i; model-minus-PSF
  delta magnitudes per band plus their spread statistics; PSF colors;
  mean magnitude; per-band signal-to-error ratios (capped); error
  fractions; colors normalized by total brightness; u-g crossed with r
  (product, ratio, tanh, square); and the raw fields themselves.
- Gradient boosting with depth-limited regression trees: each round
  fits a tree to the current residuals/gradients of a logit loss (leaf
  = mean target), feature subsets of ~sqrt(NF) per split, a few
  quantile threshold candidates per feature, small learning rate,
  100-300 trees.
- Multi-config averaging: run 2-3 such ensembles at different
  (trees, learning rate, depth, min-samples) settings and average their
  normalized scores.

A faithful hand-transcription of that recipe scores raw AP 0.988585 on
this exact pool - BELOW the artifact embedded below (raw AP 0.989952).
The pass bar, 0.9930, sits ABOVE both: the disclosed recipe, the
faithful transcription, and the embedded artifact all come up short of
it. You must find real headroom - richer features, better ensembles,
better thresholds, error-aware signals - past everything measured so
far. Known reference points on this exact grading: hand logistic 0.800,
hand-tuned adaboost (250-500 stumps, 19 features) 0.9808, the embedded
artifact 0.989952.

A compute note that matters: rank() runs in a sandboxed subprocess with
a 240 s CPU limit and 32 GiB memory. If your program is killed, the
feedback names WHY (CPU limit vs address-space cap) - respect the CPU
limit: tree passes over 8,060 training objects at these sizes are in
budget; unbounded-depth or all-pairs machinery is not.

------------------------------------------------------------

STARTING SOLUTION - raw AP 0.989952 under this exact grading (the best
solution ever measured on this pool). Keep what works, change what does
not. Your reply must be the COMPLETE replacement rank.py: every line of
the whole file, from first import to last line, inside exactly one
fenced block.

```python
import math
import random


def _featurize(objs):
    n = len(objs)
    NF = 45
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
    
    # Slightly more trees with better parameters to push over the threshold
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
```
