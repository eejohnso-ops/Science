#!/usr/bin/env python3
"""Author-side probe: AP of reference v2 components/settings (not the loop)."""
import importlib.util
import math
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location('v', ROOT / 'goals/pulsar-rank/checks/verify.py')
v = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v)
train, test, y = v.load_split()


def ap(order):
    return v.average_precision(order, y)


def run_variant(rounds, lr_b, NB, lam):
    import bisect
    N, NF = len(train), 8
    D = 2 * NF
    bounds = []
    for j in range(NF):
        col = sorted(r[j] for r in train)
        bounds.append((col[max(0, int(0.01 * len(col)))],
                       col[min(len(col) - 1, int(0.99 * len(col)))]))
    clipped = [[min(max(r[j], bounds[j][0]), bounds[j][1]) for j in range(NF)] for r in train]
    ash = [[math.asinh(c) for c in row] for row in clipped]

    def stats(cols):
        ms, ss = [], []
        for j in range(NF):
            col = [row[j] for row in cols]
            m = sum(col) / N
            s = math.sqrt(sum((c - m) ** 2 for c in col) / N)
            ms.append(m); ss.append(s or 1.0)
        return ms, ss
    m_raw, s_raw = stats(clipped)
    m_ash, s_ash = stats(ash)

    def enc(f8):
        out = [0.0] * D
        for j in range(NF):
            c = min(max(f8[j], bounds[j][0]), bounds[j][1])
            out[j] = (c - m_raw[j]) / s_raw[j]
            out[NF + j] = (math.asinh(c) - m_ash[j]) / s_ash[j]
        return out

    X = [enc(r) for r in train]
    yy = [float(r[8]) for r in train]

    # logistic
    w = [0.0] * D
    b = math.log(sum(yy) / (N - sum(yy)))
    l2, lr = 3e-4, 2.0
    for _ in range(500):
        gw = [0.0] * D; gb = 0.0
        for xi, yi in zip(X, yy):
            z = b + sum(a * c for a, c in zip(w, xi))
            p = 1.0 if z > 35 else 0.0 if z < -35 else 1.0 / (1.0 + math.exp(-z))
            e = p - yi
            gb += e
            for k in range(D):
                gw[k] += e * xi[k]
        st = lr / N
        for k in range(D):
            w[k] -= st * gw[k] + l2 * w[k]
        b -= st * gb
        lr *= 0.99
    xt = [enc(r) for r in test]
    s1 = [b + sum(a * c for a, c in zip(w, xi)) for xi in xt]

    # boosting
    edges = []
    for k in range(D):
        col = sorted(xi[k] for xi in X)
        edges.append([col[min(len(col) - 1, int((t + 1) * len(col) / NB))] for t in range(NB - 1)])
    B = [[bisect.bisect_right(edges[k], xi[k]) for k in range(D)] for xi in X]
    splits = []
    preds = [0.0] * N
    for _ in range(rounds):
        g, h = [], []
        for i in range(N):
            p = 1.0 / (1.0 + math.exp(-max(-35.0, min(35.0, preds[i]))))
            g.append(yy[i] - p); h.append(max(p * (1 - p), 1e-6))
        gs, hs = sum(g), sum(h)
        bg_ = bh_ = 0.0
        best = (0.0, -1, -1)
        for k in range(D):
            bg = [0.0] * NB; bh = [0.0] * NB
            for i in range(N):
                bi = B[i][k]; bg[bi] += g[i]; bh[bi] += h[i]
            lg = lh = 0.0
            for bi in range(NB - 1):
                lg += bg[bi]; lh += bh[bi]
                rg, rh = gs - lg, hs - lh
                gain = lg * lg / (lh + lam) + rg * rg / (rh + lam) - gs * gs / (hs + lam)
                if gain > best[0]:
                    best = (gain, k, bi)
        if best[1] < 0:
            break
        _, k, bi = best
        lg = lh = 0.0
        for i in range(N):
            if B[i][k] <= bi:
                lg += g[i]; lh += h[i]
        wl = lr_b * lg / (lh + lam)
        wr = lr_b * (gs - lg) / (hs - lh + lam)
        splits.append((k, bi, wl, wr))
        for i in range(N):
            preds[i] += wl if B[i][k] <= bi else wr
    BT = [[bisect.bisect_right(edges[k], xi[k]) for k in range(D)] for xi in xt]
    s2 = [0.0] * len(xt)
    for k, bi, wl, wr in splits:
        for i in range(len(BT)):
            s2[i] += wl if BT[i][k] <= bi else wr

    def zs(vals):
        m = sum(vals) / len(vals)
        d = (sum((x - m) ** 2 for x in vals) / len(vals)) ** 0.5 or 1.0
        return [(x - m) / d for x in vals]
    z1, z2 = zs(s1), zs(s2)
    def order_of(sc):
        return [i for _, i in sorted(((t, i) for i, t in enumerate(sc)), reverse=True)]
    return {
        'logistic': ap(order_of(z1)),
        'boost': ap(order_of(z2)),
        'blend50': ap(order_of([0.5 * a + 0.5 * b for a, b in zip(z1, z2)])),
        'blend25': ap(order_of([0.25 * a + 0.75 * b for a, b in zip(z1, z2)])),
    }


print('rounds lr NB lam -> logistic / boost / blend50 / blend25', flush=True)
for cfg in [(120, 0.10, 16, 5.0), (300, 0.10, 16, 5.0), (300, 0.05, 32, 5.0)]:
    res = run_variant(*cfg)
    print(cfg, {k: round(x, 4) for k, x in res.items()}, flush=True)
