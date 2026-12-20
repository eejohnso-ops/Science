#!/usr/bin/env python3
"""Goal-11 disclosure probe (pre-launch, before any scored ask).

The goal-11 seed will DISCLOSE the Night-10 winning mechanism in prose
(no code, no hidden-split statistics): gradient-boosted ensembles of
depth-limited regression trees over ~45 engineered photometric features
with multi-config averaging. To lock bar11 we must first MEASURE what
faithfully realizing that prose spec scores on the graded split.

This probe is written from the disclosed description ONLY:
  - features: model colors (adjacent pairs + u-z, u-r, g-i), model-minus-
    PSF delta mags (+dm0-dm4), PSF colors (u-g, g-r, u-z), mean model
    mag, r, psf-r, delta-mag mean/std/spread, per-band SNR capped at 200,
    error fractions, colors normalized by total brightness, u-g x r
    interaction, u-g/r ratio, tanh(2*(u-g)), (u-g)^2, raw 20 fields
  - learner: gradient boosting on regression trees (sampled feature
    subsets ~sqrt(NF), quantile split thresholds, depth ~4-8, min
    samples leaves), logit/prediction-style objective, small learning
    rate, several hundred trees, averaged over 2-3 hyperparameter configs
It may pick its own numeric details EXCEPT hidden-split statistics (no
prevalence constants, no per-feature APs). One shot: the code as written
gets graded; the number locks bar11 via the pre-registered rule.
"""
import importlib.util
import math
import random
import time

spec = importlib.util.spec_from_file_location(
    "v", "/home/eejohnso/Projects/Science/goals/sdssq-10/checks/verify.py")
v = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v)

train, test, y_test = v.load_split()


def feats(o):
    u, g, r, i, z = o["u"], o["g"], o["r"], o["i"], o["z"]
    ue, ge, re_, ie, ze = o["ue"], o["ge"], o["re"], o["ie"], o["ze"]
    pu, pg, pr, pi, pz = o["pu"], o["pg"], o["pr"], o["pi"], o["pz"]
    c, cp, e = [u, g, r, i, z], [pu, pg, pr, pi, pz], [ue, ge, re_, ie, ze]
    dm = [cp[b] - c[b] for b in range(5)]
    f = []
    for a in range(4):
        f.append(c[a] - c[a + 1])
    f += [u - z, u - r, g - i]
    f += dm + [dm[0] - dm[4]]
    f += [pu - pg, pg - pr, pu - pz]
    f += [sum(c) / 5.0, c[2], cp[2]]
    mdm = sum(dm) / 5.0
    vd = sum((x - mdm) ** 2 for x in dm) / 5.0
    f += [mdm, math.sqrt(vd), dm[2] - dm[0]]
    for b in range(5):
        f.append(min(c[b] / max(e[b], 1e-30), 200.0))
    se = sum(max(x, 1e-30) for x in e)
    for b in range(5):
        f.append(max(e[b], 1e-30) / se)
    tot = sum(abs(x) for x in c) + 1e-30
    for a in range(4):
        f.append((c[a] - c[a + 1]) / tot)
    ug = u - g
    f += [ug * r, ug / max(abs(r), 1e-30), math.tanh(2.0 * ug), ug * ug]
    for k in v.FEATS:
        f.append(o[k])
    return f


class Node:
    __slots__ = ("f", "t", "l", "r", "val")

    def __init__(self, val=0.0):
        self.f, self.t, self.l, self.r, self.val = -1, 0.0, None, None, val


def build(X, y, rng, depth, max_depth, min_samp, thresholds):
    n = len(y)
    if depth >= max_depth or n < min_samp or sum(y) in (0, n):
        return Node(sum(y) / n)
    nf = len(X[0])
    k = max(4, int(math.sqrt(nf)))
    cols = rng.sample(range(nf), k)
    best_gain, bf, bt = 1e-9, -1, 0.0
    base = sum(y) / n
    base_imp = base * (1 - base)
    for j in cols:
        vals = sorted(X[q][j] for q in range(n))
        for q in thresholds:
            t = vals[min(n - 1, int(n * q))]
            n1 = s1 = 0
            for q in range(n):
                if X[q][j] >= t:
                    n1 += 1
                    s1 += y[q]
            n0 = n - n1
            if n1 < 2 or n0 < 2:
                continue
            p1, p0 = s1 / n1, (sum(y) - s1) / n0
            imp = (n1 * p1 * (1 - p1) + n0 * p0 * (1 - p0)) / n
            gain = base_imp - imp
            if gain > best_gain:
                best_gain, bf, bt = gain, j, t
    if bf < 0:
        return Node(base)
    node = Node()
    node.f, node.t = bf, bt
    Xa, ya, Xb, yb = [], [], [], []
    for q in range(n):
        if X[q][bf] < bt:
            Xa.append(X[q]); ya.append(y[q])
        else:
            Xb.append(X[q]); yb.append(y[q])
    node.l = build(Xa, ya, rng, depth + 1, max_depth, min_samp, thresholds)
    node.r = build(Xb, yb, rng, depth + 1, max_depth, min_samp, thresholds)
    return node


def predict(node, x):
    while node.f >= 0:
        node = node.l if x[node.f] < node.t else node.r
    return node.val


def boost(Xtr, ytr, n_est, lr, max_depth, min_samp, seed):
    rng = random.Random(seed)
    F = [0.0 for _ in ytr]
    trees = []
    for _ in range(n_est):
        # gradient step toward the label for a logit loss: pseudo-residuals
        p = [1.0 / (1.0 + math.exp(-x if -50 < x < 50 else (50 if x > 0 else -50)))
             for x in F]
        resid = [(b - a) / max(a * (1 - a), 1e-6) for a, b in zip(p, ytr)]
        t = build(Xtr, resid, rng, 0, max_depth, min_samp, (0.25, 0.5, 0.75))
        trees.append(t)
        for q in range(len(F)):
            F[q] += lr * predict(t, Xtr[q])
    return trees


def ens_pred(trees, X):
    return [sum(predict(t, x) for t in trees) for x in X]


def main():
    t0 = time.perf_counter()
    Xtr = [feats(o) for o, _ in train]
    Xte = [feats(o) for o in test]
    ytr = [l for _, l in train]
    total = [0.0] * len(Xte)
    cfgs = [(140, 0.10, 5, 20, 11), (120, 0.05, 7, 12, 12),
            (100, 0.15, 4, 30, 13)]
    for n_est, lr, md, ms, sd in cfgs:
        trees = boost(Xtr, ytr, n_est, lr, md, ms, sd)
        s = ens_pred(trees, Xte)
        m = max(abs(x) for x in s) or 1.0
        total = [a + b / m for a, b in zip(total, s)]
        print("cfg", (n_est, lr, md, ms), "done at", round(time.perf_counter() - t0, 1), "s", flush=True)
    order = sorted(range(len(Xte)), key=lambda i: -total[i])
    ap = v.average_precision(order, y_test)
    print("PROBE AP %.6f  (%.1f s, %d features)" % (ap, time.perf_counter() - t0, len(Xtr[0])))


if __name__ == "__main__":
    main()
