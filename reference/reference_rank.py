#!/usr/bin/env python3
"""Hand-written reference solution for the pulsar-rank goal.

Plain logistic regression, full-batch gradient descent, stdlib only, on the
8 raw (standardized) features — exactly the baseline the STARTER brief
names. This file calibrates the verifier (its raw AP anchors SCORE 1.00);
it is deliberately NOT copied into the loop workspace (that first attempt
belongs to the model).

Contract: rank(train_rows, test_rows) -> permutation of test indices,
most-pulsar-like first.
"""


def rank(train_rows, test_rows):
    import math

    n_feat = 8
    y = [int(r[8]) for r in train_rows]
    n = len(y)

    # standardize on training statistics only
    means = [sum(r[j] for r in train_rows) / n for j in range(n_feat)]
    stds = [math.sqrt(sum((r[j] - means[j]) ** 2 for r in train_rows) / n)
            for j in range(n_feat)]
    stds = [s if s > 1e-12 else 1.0 for s in stds]

    x = [[(r[j] - means[j]) / stds[j] for j in range(n_feat)] for r in train_rows]

    pos = sum(y)
    w = [0.0] * n_feat
    b = math.log(pos / (n - pos))  # start at the base rate
    lr = 1.0
    l2 = 1e-4
    for _ in range(150):
        gw = [0.0] * n_feat
        gb = 0.0
        for xi, yi in zip(x, y):
            z = b + sum(wj * xj for wj, xj in zip(w, xi))
            if z > 35.0:
                p = 1.0
            elif z < -35.0:
                p = 0.0
            else:
                p = 1.0 / (1.0 + math.exp(-z))
            e = p - yi
            gb += e
            for j in range(n_feat):
                gw[j] += e * xi[j]
        step = lr / n
        for j in range(n_feat):
            w[j] -= step * gw[j] + l2 * w[j]
        b -= step * gb
        lr *= 0.98

    scored = []
    for i, r in enumerate(test_rows):
        z = b + sum(w[j] * (r[j] - means[j]) / stds[j] for j in range(n_feat))
        scored.append((-z, i))
    scored.sort()
    return [i for _, i in scored]
