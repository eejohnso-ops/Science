#!/usr/bin/env python3
"""Hand reference for the sdssq ruler: a plain stdlib logistic regression
over photometric color features, trained on the provided train labels.
Deterministic (seeded shuffle, fixed epochs). This is the ladder's
reference mechanism - the author's own simple supervised baseline;
its measured raw AP through the sandbox is the reference level quoted
in seed.md and used to place the bars.
"""
import math
import random


def _feat(o):
    return [o["u"] - o["g"], o["g"] - o["r"], o["r"] - o["i"],
            o["i"] - o["z"], o["r"], o["g"],
            o["u"] - o["pu"], o["g"] - o["pg"], o["r"] - o["pr"],
            o["i"] - o["pi"], o["z"] - o["pz"]]


def rank(train, test):
    X = [_feat(o) for o, _y in train]
    y = [float(lb) for _o, lb in train]
    n = len(X[0])
    m = len(X)
    mu = [sum(x[j] for x in X) / m for j in range(n)]
    sd = [(sum((x[j] - mu[j]) ** 2 for x in X) / m) ** 0.5 or 1.0
          for j in range(n)]
    A = [[(x[j] - mu[j]) / sd[j] for j in range(n)] for x in X]
    w = [0.0] * n
    b = 0.0
    rng = random.Random(20261220)
    idx = list(range(m))
    epochs = 800
    for ep in range(epochs):
        lr = 0.02 * (0.5 + 0.5 * (1 - ep / epochs))
        rng.shuffle(idx)
        for i in idx:
            xi, yi = A[i], y[i]
            z = b + sum(w[j] * xi[j] for j in range(n))
            p = 1.0 / (1.0 + math.exp(max(-30.0, min(30.0, z))))
            g = p - yi
            for j in range(n):
                w[j] -= lr * g * xi[j]
            b -= lr * g
    scores = []
    for o in test:
        x = _feat(o)
        scores.append(b + sum(w[j] * (x[j] - mu[j]) / sd[j]
                              for j in range(n)))
    return sorted(range(len(test)), key=lambda i: -scores[i])
