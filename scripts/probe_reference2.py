#!/usr/bin/env python3
"""Author-side probe 2: stronger reference options. AP measured on hidden split
by the goal author only to FIX the yardstick; nothing here enters the loop."""
import importlib.util
import math
import pathlib
import random

ROOT = pathlib.Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location('v', ROOT / 'goals/pulsar-rank/checks/verify.py')
v = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v)
train, test, y = v.load_split()
N, NF = len(train), 8


def ap(order):
    return v.average_precision(order, y)


def order_of(sc):
    return [i for _, i in sorted(((t, i) for i, t in enumerate(sc)), reverse=True)]


def zs(vals):
    m = sum(vals) / len(vals)
    d = (sum((x - m) ** 2 for x in vals) / len(vals)) ** 0.5 or 1.0
    return [(x - m) / d for x in vals]


def encode(train_rows, test_rows):
    """A: clipped-z + asinh-z; plus rank-percentile columns -> 24 cols."""
    bounds = []
    for j in range(NF):
        col = sorted(r[j] for r in train_rows)
        bounds.append((col[max(0, int(0.01 * len(col)))],
                       col[min(len(col) - 1, int(0.99 * len(col)))]))
    cols_sorted = [sorted(min(max(r[j], bounds[j][0]), bounds[j][1])
                          for r in train_rows) for j in range(NF)]
    ash_cols = [sorted(math.asinh(c) for c in col) for col in cols_sorted]

    def stats(ccols):
        ms, ss = [], []
        for col in ccols:
            m = sum(col) / len(col)
            s = math.sqrt(sum((c - m) ** 2 for c in col) / len(col))
            ms.append(m); ss.append(s or 1.0)
        return ms, ss
    m_raw, s_raw = stats(cols_sorted)
    m_ash, s_ash = stats(ash_cols)

    import bisect

    def enc(f8):
        out = [0.0] * (3 * NF)
        for j in range(NF):
            c = min(max(f8[j], bounds[j][0]), bounds[j][1])
            out[j] = (c - m_raw[j]) / s_raw[j]
            a = math.asinh(c)
            out[NF + j] = (a - m_ash[j]) / s_ash[j]
            r = (bisect.bisect_left(ash_cols[j], a) + bisect.bisect_right(ash_cols[j], a)) / 2
            out[2 * NF + j] = 2 * (r / len(train_rows)) - 1
        return out
    return enc


def gd_logistic(X, yy, iters=500, l2=3e-4, lr0=2.0, decay=0.99):
    n, D = len(X), len(X[0])
    w = [0.0] * D
    b = math.log(sum(yy) / (n - sum(yy)))
    lr = lr0
    for _ in range(iters):
        gw = [0.0] * D; gb = 0.0
        for xi, yi in zip(X, yy):
            z = b + sum(a * c for a, c in zip(w, xi))
            p = 1.0 if z > 35 else 0.0 if z < -35 else 1.0 / (1.0 + math.exp(-z))
            e = p - yi
            gb += e
            for k in range(D):
                gw[k] += e * xi[k]
        st = lr / n
        for k in range(D):
            w[k] -= st * gw[k] + l2 * w[k]
        b -= st * gb
        lr *= decay
    return w, b


def score_lin(w, b, X):
    return [b + sum(a * c for a, c in zip(w, xi)) for xi in X]


def quad(X):
    """add pairwise products+squares of the first 8 columns -> D+36"""
    out = []
    for xi in X:
        base = list(xi)
        for i in range(8):
            for j in range(i, 8):
                base.append(xi[i] * xi[j])
        out.append(base)
    return out


enc = encode(train, test)
XA = [enc(r) for r in train]
XT = [enc(r) for r in test]
yy = [float(r[8]) for r in train]

# P1: 24-col GD logistic, tuned L2
for l2 in (1e-4, 3e-4, 1e-3):
    w, b = gd_logistic(XA, yy, iters=400, l2=l2)
    print('P1 24col l2=%g AP=%.4f' % (l2, ap(order_of(zs(score_lin(w, b, XT))))), flush=True)

# P2: IRLS logistic on quad(24) = 60 cols, L2 tuned
import itertools


def irls(X, yy, l2=1e-2, iters=8):
    n, D = len(X), len(X[0])
    w = [0.0] * D
    b = 0.0
    for _ in range(iters):
        H = [[0.0] * (D + 1) for _ in range(D + 1)]
        gvec = [0.0] * (D + 1)
        for xi, yi in zip(X, yy):
            z = b + sum(a * c for a, c in zip(w, xi))
            p = 1.0 if z > 35 else 0.0 if z < -35 else 1.0 / (1.0 + math.exp(-z))
            h = max(p * (1 - p), 1e-6)
            e = yi - p
            xib = xi + [1.0]
            for a in range(D + 1):
                gvec[a] += e * xib[a]
                xa = xib[a] * h
                row = H[a]
                for c in range(a, D + 1):
                    row[c] += xa * xib[c]
        for a in range(D):
            H[a][a] += l2 * n
        H[D][D] += l2 * n
        # solve (D+1)x(D+1)
        m = D + 1
        A = [H[i] + [gvec[i]] for i in range(m)]
        for c in range(m):
            piv = max(range(c, m), key=lambda r: abs(A[r][c]))
            A[c], A[piv] = A[piv], A[c]
            pv = A[c][c] or 1e-9
            for r in range(m):
                if r != c:
                    f = A[r][c] / pv
                    if f:
                        for k in range(c, m + 1):
                            A[r][k] -= f * A[c][k]
        sol = [A[i][m] / (A[i][i] or 1e-9) for i in range(m)]
        for k in range(D):
            w[k] += sol[k]
        b += sol[D]
    return w, b


XQA, XQT = quad(XA), quad(XT)
for l2 in (3e-3, 1e-2):
    w, b = irls(XQA, yy, l2=l2)
    print('P2 irls60 l2=%g AP=%.4f' % (l2, ap(order_of(zs(score_lin(w, b, XQT))))), flush=True)

# P3: bagged GD logistic on 24 cols (bootstrap, 5 bags)
rng = random.Random(99)
preds = []
for _ in range(5):
    idx = [rng.randrange(N) for _ in range(N)]
    Xb = [XA[i] for i in idx]
    yb = [yy[i] for i in idx]
    w, b = gd_logistic(Xb, yb, iters=250, l2=3e-4)
    preds.append(zs(score_lin(w, b, XT)))
avg = [sum(p[i] for p in preds) / len(preds) for i in range(len(test))]
print('P3 bagged5 AP=%.4f' % ap(order_of(zs(avg))), flush=True)
