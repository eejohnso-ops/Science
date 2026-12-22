"""Reference artifact for gaia-lpv-1: plain logistic regression over the 54
given stats (z-scored), SGD in pure python. Deliberately ordinary - this is
the level the seed discloses; the sdssq reference was a plain logistic too.
Budget check: 25k x 54 x 12 epochs must stay well inside the 240 s cap."""
import math


def rank(train, test):
    feats, ys = [t[0] for t in train], [t[1] for t in train]
    n, d = len(feats), len(feats[0])
    mu = [sum(f[j] for f in feats) / n for j in range(d)]
    sd = [max(math.sqrt(sum((f[j] - mu[j]) ** 2 for f in feats) / n), 1e-9)
          for j in range(d)]
    X = [[(f[j] - mu[j]) / sd[j] for j in range(d)] for f in feats]
    w = [0.0] * d
    b = 0.0
    lr = 0.1
    for _ in range(12):
        for x, y in zip(X, ys):
            z = b + sum(wj * v for wj, v in zip(w, x))
            p = 1.0 / (1.0 + math.exp(-z if -50 < z < 50 else (50 if z > 0 else -50)))
            g = p - y
            b -= lr * g
            for j in range(d):
                w[j] -= lr * g * x[j]
    scores = [b + sum(w[j] * ((v - mu[j]) / sd[j]) for j, v in enumerate(f)) for f in test]
    return sorted(range(len(test)), key=lambda i: -scores[i])
