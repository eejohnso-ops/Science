import math


def _fit(x, y):
    best = (-1.0, 0.0)
    for k in range(120):
        p = 0.29 + 0.28 * k / 119
        c = sum(yi * math.cos(2 * math.pi * xi / p) for xi, yi in zip(x, y))
        s = sum(yi * math.sin(2 * math.pi * xi / p) for xi, yi in zip(x, y))
        pw = c * c + s * s
        if pw > best[0]:
            best = (pw, p)
    f = 1.0 / best[1]
    n = len(y)
    mu = sum(y) / n
    amps = []
    for k in (1, 2, 3):
        c = sum((yi - mu) * math.cos(2 * math.pi * f * k * xi)
                for xi, yi in zip(x, y)) * 2 / n
        s = sum((yi - mu) * math.sin(2 * math.pi * f * k * xi)
                for xi, yi in zip(x, y)) * 2 / n
        amps.append(math.hypot(c, s))
    return amps


def rank(train_curves, test_curves):
    stats = []
    for x, y, e in test_curves:
        a = _fit(x, y)
        stats.append(math.sqrt(a[1] * a[1] + a[2] * a[2]))
    return sorted(range(len(test_curves)), key=lambda i: -stats[i])
