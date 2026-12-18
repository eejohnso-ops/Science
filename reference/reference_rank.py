#!/usr/bin/env python3
"""Hand-written reference solution for the pulsar-rank goal (v3, 2026-12-18).

History (all measured through the full sandbox on the hidden split):
  v1 plain logistic, 8 standardized raw features      AP 0.8990  (8798f5e)
  v2 clipped-z+asinh-z logistic x boosted-stumps soup  AP 0.9186  (this file's v2 commit)
  v3 (this): 24-column encoding + GD logistic          AP 0.9202  <- anchor
Plus probes (scripts/probe_reference*.py): IRLS with 36 quadratic terms 0.9213
but ~90 s (too near the sandbox limit to be a fair artifact); bagged
logistic 0.9201; boosted stumps 0.90-0.91. Simple-model plateau ~0.92 was
confirmed from three directions; published >0.94 PR-AUC needs heavy GBM/RF
machinery outside this sandbox's honest reach.

Why the pass bar is NOT the reference: all three cold model drafts from the
smoke run (0.9117/0.9141/0.9229) sat at the plateau too - anchoring pass at
the reference leaves the nightly ladder no gradient. The verifier therefore
normalizes against an absolute bar AP_PASS=0.9300 (documented in seed.md);
this reference stays as calibration context (score ~0.99, the brief's
"reference >= 0.90" sanity anchor, and a human-readable target on the
feedback line).

Encoding: per raw feature j: clip to train 1st/99th pct, then THREE columns:
z(clip), z(asinh(clip)), and centered rank-percentile of asinh(clip).
GD logistic: 400 full-batch steps, lr 2.0 x 0.99^t, L2 1e-4, intercept
starts at the base-rate logit. Deterministic; ~8 s CPU.

Contract: rank(train_rows, test_rows) -> permutation of test indices,
most-pulsar-like first.
"""
import math


def rank(train_rows, test_rows):
    import bisect

    N = len(train_rows)
    NF = 8
    D = 3 * NF

    bounds = []
    for j in range(NF):
        col = sorted(r[j] for r in train_rows)
        bounds.append((col[max(0, int(0.01 * len(col)))],
                       col[min(len(col) - 1, int(0.99 * len(col)))]))
    clip_cols = [sorted(min(max(r[j], bounds[j][0]), bounds[j][1])
                        for r in train_rows) for j in range(NF)]
    ash_cols = [[math.asinh(c) for c in col] for col in clip_cols]

    def fit(ccols):
        ms, ss = [], []
        for col in ccols:
            m = sum(col) / N
            s = math.sqrt(sum((c - m) ** 2 for c in col) / N)
            ms.append(m)
            ss.append(s if s > 1e-12 else 1.0)
        return ms, ss

    m_raw, s_raw = fit(clip_cols)
    m_ash, s_ash = fit(ash_cols)

    def enc(feat8):
        out = [0.0] * D
        for j in range(NF):
            c = min(max(feat8[j], bounds[j][0]), bounds[j][1])
            out[j] = (c - m_raw[j]) / s_raw[j]
            a = math.asinh(c)
            out[NF + j] = (a - m_ash[j]) / s_ash[j]
            r = (bisect.bisect_left(ash_cols[j], a)
                 + bisect.bisect_right(ash_cols[j], a)) / 2.0
            out[2 * NF + j] = 2.0 * (r / N) - 1.0
        return out

    X = [enc(r) for r in train_rows]
    y = [float(r[8]) for r in train_rows]

    w = [0.0] * D
    b = math.log(sum(y) / (N - sum(y)))
    l2 = 1e-4
    lr = 2.0
    for _ in range(400):
        gw = [0.0] * D
        gb = 0.0
        for xi, yi in zip(X, y):
            z = b + sum(wk * xk for wk, xk in zip(w, xi))
            p = 1.0 if z > 35 else 0.0 if z < -35 else 1.0 / (1.0 + math.exp(-z))
            e = p - yi
            gb += e
            for k in range(D):
                gw[k] += e * xi[k]
        step = lr / N
        for k in range(D):
            w[k] -= step * gw[k] + l2 * w[k]
        b -= step * gb
        lr *= 0.99

    scores = [(b + sum(wk * xk for wk, xk in zip(w, enc(r))), i)
              for i, r in enumerate(test_rows)]
    scores.sort(reverse=True)
    return [i for _, i in scores]
