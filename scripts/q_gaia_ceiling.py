#!/usr/bin/env python3
"""Q14: Gaia LPV hand CEILING probe - can hand engineering convert the
anatomy-certified headroom (top-400 contaminants are separable, contradiction
0.001) where brute force (+0.008) failed?

Mechanisms, all on the ladder feature set (54 stats + 2 colors), ladder split
20261222 for comparability with A=0.9212 / C_deep=0.9290:
  M1  A (60-tree ladder recipe) - baseline
  M2  two-stage boundary expert: 3-fold OOF A scores; local expert (30-tree
      boost incl. A's score as a feature) re-ranks the top-1500 candidates.
      Directly attacks the 83-contaminants-in-the-top-400 finding.
  M3  interactions: top-10 univariate features -> all pairwise products +
      squares added to the feature matrix, 60-tree boost.
  M4  bagged A: 3 independent A fits (seeds 5/11/17), z-scored rank average
      (variance reduction - the loop's forest got this partly for free).
  M5  M2 on top of M4 (bagged score feeds the boundary expert).
Pool-parallel per the CPU policy. If a mechanism beats A by >= +0.015 HERE,
validate paired vs A on fresh probe seeds 20270220-23 (burned by this use;
they never feed a scored-run headline).
"""
import multiprocessing
import pathlib
import random
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import q_gaia_ladder as QL  # boost/predict/average_precision (v2 fixed)

SLICE = ROOT / "data" / "gaia_vari" / "ruler50k.tsv"
LABEL = "in_vari_long_period_variable"
SPLIT_SEED = 20261222
import hashlib

TRAIN, TEST = [], []   # (sid, feats56, y) via fork inheritance


def load():
    raw = SLICE.read_text().splitlines()
    lines = [l for l in raw if "\t" in l]
    head = lines[0].split("\t")
    li = head.index(LABEL)
    fcols = [i for i, h in enumerate(head)
             if not h.startswith("in_vari_") and h not in ("source_id", "solution_id")]
    pos = {head[i]: p for p, i in enumerate(fcols)}   # name -> position in feats
    rows = []
    for l in lines[1:]:
        c = l.split("\t")
        try:
            f = [0.0 if (v in ("", "\\N", "NULL") or set(v) <= {"-"}) else float(v)
                 for v in (c[i] for i in fcols)]
        except ValueError:
            continue
        sid = c[head.index("source_id")]
        if set(sid) <= {"-"}:
            continue                      # ghost preamble row (verifier convention)
        rows.append((sid,
                     f + [f[pos["mean_mag_g_fov"]] - f[pos["mean_mag_bp"]],
                          f[pos["mean_mag_bp"]] - f[pos["mean_mag_rp"]]],
                     1 if c[li] == "true" else 0))
    return rows


def boost_scores(Xtr, ytr, Xte, seed=5, n=60, depth=5, lr=0.10):
    trees = QL.boost(Xtr, ytr, n_est=n, lr=lr, max_depth=depth, min_samp=40, seed=seed)
    return [sum(QL.predict(tr, xt) for tr in trees) for xt in Xte]


def ranks01(scores):
    order = sorted(range(len(scores)), key=lambda i: -scores[i])
    r = [0.0] * len(scores)
    n = len(scores)
    for rank, i in enumerate(order):
        r[i] = 1.0 - rank / n
    return r


def m1():
    Xtr = [r[1] for r in TRAIN]; ytr = [r[2] for r in TRAIN]
    Xte = [r[1] for r in TEST];  yte = [r[2] for r in TEST]
    s = boost_scores(Xtr, ytr, Xte, seed=5)
    return "M1_A", QL.average_precision(sorted(range(len(yte)), key=lambda i: -s[i]), yte), None


def two_stage(base_scores_tr_oof, base_scores_te, Xtr_full, ytr_full, Xtr_aug, Xte_aug, yte, k=1500):
    """local expert on the decision boundary; base score included as feature."""
    order = sorted(range(len(base_scores_tr_oof)), key=lambda i: -base_scores_tr_oof[i])
    top_tr = order[:k * 3]                       # candidate pool for the local learner
    Xl = [Xtr_aug[i] for i in top_tr]; yl = [ytr_full[i] for i in top_tr]
    trees = QL.boost(Xl, yl, n_est=30, lr=0.10, max_depth=4, min_samp=25, seed=21)
    local = [sum(QL.predict(tr, xte) for tr in trees) for xte in Xte_aug]
    # blend: rank-average of base and local over the TEST top-k only; outside
    # the top-k by base score, order unchanged.
    te_order = sorted(range(len(base_scores_te)), key=lambda i: -base_scores_te[i])
    top_te = te_order[:k]
    rb = ranks01([base_scores_te[i] for i in top_te])
    rl = ranks01([local[i] for i in top_te])
    blend = [rb[j] + rl[j] for j in range(len(top_te))]
    bo = sorted(range(len(top_te)), key=lambda j: -blend[j])
    final_order = [top_te[j] for j in bo] + te_order[k:]
    return QL.average_precision(final_order, yte)


def m2():
    Xtr = [r[1] for r in TRAIN]; ytr = [r[2] for r in TRAIN]
    Xte = [r[1] for r in TEST];  yte = [r[2] for r in TEST]
    n = len(TRAIN)
    idx = list(range(n)); random.Random(31).shuffle(idx)
    folds = [idx[i::3] for i in range(3)]
    oof = [0.0] * n
    for fi, fold in enumerate(folds):
        rest = [i for i in idx if i not in set(fold)]     # small n=25k: fine
        s = boost_scores([Xtr[i] for i in rest], [ytr[i] for i in rest],
                         [Xtr[i] for i in fold], seed=5 + fi, n=45, depth=5)
        for j, i in enumerate(fold):
            oof[i] = s[j]
    s_te = boost_scores(Xtr, ytr, Xte, seed=5)
    # augmented: base score as feature (scaled into [0,1])
    rb_tr = ranks01(oof); rb_te = ranks01(s_te)
    Xtr_aug = [x + [rb_tr[i]] for i, x in enumerate(Xtr)]
    Xte_aug = [x + [rb_te[i]] for i, x in enumerate(Xte)]
    ap = two_stage(oof, s_te, Xtr, ytr, Xtr_aug, Xte_aug, yte)
    return "M2_two_stage", ap, None


def m3():
    Xtr = [r[1] for r in TRAIN]; ytr = [r[2] for r in TRAIN]
    Xte = [r[1] for r in TEST];  yte = [r[2] for r in TEST]
    d = len(Xtr[0])
    # univariate lift per feature (mean(y|feature quartile spread proxy): corr)
    def corr(j):
        xs = [x[j] for x in Xtr]
        mx = sum(xs) / n2; my = sum(ytr) / n2
        num = sum((xs[i] - mx) * (ytr[i] - my) for i in range(n2))
        vx = sum((v - mx) ** 2 for v in xs) ** 0.5
        vy = sum((v - my) ** 2 for v in ytr) ** 0.5
        return abs(num) / max(vx * vy, 1e-9)
    n2 = len(Xtr)
    top = sorted(range(d), key=lambda j: -corr(j))[:10]
    def aug(x):
        ext = [x[j] * x[j] for j in top]
        ext += [x[a] * x[b] for ai, a in enumerate(top) for b in top[ai + 1:]]
        return x + ext
    s = boost_scores([aug(x) for x in Xtr], ytr, [aug(x) for x in Xte], seed=5)
    return "M3_interactions", QL.average_precision(sorted(range(len(yte)), key=lambda i: -s[i]), yte), None


def m4():
    Xtr = [r[1] for r in TRAIN]; ytr = [r[2] for r in TRAIN]
    Xte = [r[1] for r in TEST];  yte = [r[2] for r in TEST]
    rs = []
    for seed in (5, 11, 17):
        s = boost_scores(Xtr, ytr, Xte, seed=seed)
        rs.append(ranks01(s))
    fin = [a + b + c for a, b, c in zip(*rs)]
    return "M4_bagged", QL.average_precision(sorted(range(len(yte)), key=lambda i: -fin[i]), yte), None


def m5():
    # bagged base feeding the boundary expert
    Xtr = [r[1] for r in TRAIN]; ytr = [r[2] for r in TRAIN]
    Xte = [r[1] for r in TEST];  yte = [r[2] for r in TEST]
    n = len(TRAIN)
    idx = list(range(n)); random.Random(31).shuffle(idx)
    folds = [idx[i::3] for i in range(3)]
    oof = [0.0] * n
    for fi, fold in enumerate(folds):
        rest = [i for i in idx if i not in set(fold)]
        acc = [0.0] * len(fold)
        for seed in (5, 11):
            s = boost_scores([Xtr[i] for i in rest], [ytr[i] for i in rest],
                             [Xtr[i] for i in fold], seed=seed + fi, n=40, depth=5)
            r = ranks01(s)
            acc = [a + b for a, b in zip(acc, r)]
        for j, i in enumerate(fold):
            oof[i] = acc[j]
    s_te = boost_scores(Xtr, ytr, Xte, seed=5)   # base for global ordering
    rb_tr = ranks01(oof); rb_te = ranks01(s_te)
    Xtr_aug = [x + [rb_tr[i]] for i, x in enumerate(Xtr)]
    Xte_aug = [x + [rb_te[i]] for i, x in enumerate(Xte)]
    ap = two_stage(oof, s_te, Xtr, ytr, Xtr_aug, Xte_aug, yte)
    return "M5_bagged_two_stage", ap, None


def main():
    rows = load()
    half = lambda sid: int(hashlib.md5(f"{sid}:{SPLIT_SEED}".encode()).hexdigest()[:8], 16) % 2
    train = [r for r in rows if half(r[0]) == 0]
    test = [r for r in rows if half(r[0]) == 1]
    global TRAIN, TEST
    TRAIN, TEST = train, test
    print(f"rows {len(rows)} train {len(train)} test {len(test)} pos_te {sum(r[2] for r in test)}",
          flush=True)
    t0 = time.perf_counter()
    with multiprocessing.Pool(5) as pool:
        out = pool.map(_run, [m1, m2, m3, m4, m5])
    for name, ap in out:
        print(f"{name}: AP {ap:.4f}  ({time.perf_counter()-t0:.0f}s)", flush=True)


def _run(fn):
    name, ap, _ = fn()
    return name, ap


if __name__ == "__main__":
    main()
