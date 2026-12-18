import math
import statistics
from collections import Counter

def _fit_logistic(X, y, iters=600, l2=1e-3):
    n = len(X)
    if n == 0:
        return [0.0] * (len(X[0]) if X else 9)
    d = len(X[0])
    w = [0.0] * (d + 1)

    mean = [0.0] * d
    std = [0.0] * d
    for j in range(d):
        s = 0.0
        for i in range(n):
            s += X[i][j]
        mean[j] = s / n
        s2 = 0.0
        for i in range(n):
            v = X[i][j] - mean[j]
            s2 += v * v
        std[j] = math.sqrt(s2 / n) or 1.0

    Z = [[(X[i][j] - mean[j]) / std[j] for j in range(d)] + [1.0] for i in range(n)]

    eta = 0.5
    prev_loss = None
    for _ in range(iters):
        p = [0.0] * n
        loss = 0.0
        for i in range(n):
            z = 0.0
            zi = Z[i]
            for j in range(d + 1):
                z += w[j] * zi[j]
            if z > 35.0:
                pz = 1.0
            elif z < -35.0:
                pz = 0.0
            else:
                pz = 1.0 / (1.0 + math.exp(-z))
            p[i] = pz
            yi = y[i]
            loss += -(yi * math.log(pz) + (1 - yi) * math.log(1 - pz)) if (0 < pz < 1) else 0.0

        grad = [0.0] * (d + 1)
        for i in range(n):
            err = p[i] - y[i]
            zi = Z[i]
            for j in range(d + 1):
                grad[j] += err * zi[j]

        for j in range(d + 1):
            if j < d:
                grad[j] = grad[j] / n + l2 * w[j]
            else:
                grad[j] = grad[j] / n

        maxg = 0.0
        for g in grad:
            ag = abs(g)
            if ag > maxg:
                maxg = ag
        if maxg < 1e-9:
            break
        eta_try = eta
        base_loss = loss / n + 0.5 * l2 * sum(w[j] * w[j] for j in range(d))
        improved = False
        for _t in range(4):
            nw = [w[j] - eta_try * grad[j] for j in range(d + 1)]
            nloss = 0.0
            for i in range(n):
                z = 0.0
                zi = Z[i]
                for j in range(d + 1):
                    z += nw[j] * zi[j]
                if z > 35.0:
                    pz = 1.0
                elif z < -35.0:
                    pz = 0.0
                else:
                    pz = 1.0 / (1.0 + math.exp(-z))
                yi = y[i]
                nloss += -(yi * math.log(pz) + (1 - yi) * math.log(1 - pz)) if (0 < pz < 1) else 0.0
            nloss = nloss / n + 0.5 * l2 * sum(nw[j] * nw[j] for j in range(d))
            if nloss <= base_loss:
                improved = True
                break
            eta_try *= 0.4
        if not improved:
            eta *= 0.5
            if eta < 1e-6:
                break
            continue
        w = nw
        eta = min(eta * 1.3, 2.0)
        if prev_loss is not None and abs(prev_loss - nloss) < 1e-9:
            break
        prev_loss = nloss

    return [w[j] / std[j] for j in range(d)] + [w[d] - sum(w[j] * mean[j] / std[j] for j in range(d))]


def rank(train_rows, test_rows):
    raw = [[r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7]] for r in train_rows]
    y = [int(r[8]) for r in train_rows]
    w = _fit_logistic(raw, y)

    def score_row(x):
        s = w[8]
        for j in range(8):
            s += w[j] * x[j]
        return s

    scored = [(score_row([r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7]]), i) for i, r in enumerate(test_rows)]
    scored.sort(key=lambda t: (-t[0], t[1]))
    return [idx for _, idx in scored]
