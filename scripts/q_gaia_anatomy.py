#!/usr/bin/env python3
"""Q11: LPV error anatomy + ceiling probe on the pinned 50k ruler slice.

Purpose (bar-setting gate, mirrors the sdssq q1 anatomy that closed that arc):
1. Is the boost ladder's residual (0.9212 AP) LABEL NOISE - test LPVs sitting in
   the middle of non-LPV feature space, and non-LPV 'twins' ranked high - or
   structure a better artifact can still find?
2. Ceiling probe: a deliberately deeper boost (150 trees) = what these 56 stats
   reach with brute force. The sdssq lesson: champion EXCEEDED the hand ladder
   (0.9916 vs 0.9808 probe) via new features, so the ladder gauges band
   steepness, not the champion's true ceiling.

Slices identical to the ladder (split seed 20261222, same loader) so the
anatomy's AP numbers are directly comparable to ladder_ruler50k.md.
Boost fits (ladder-recipe A, deep probe C) run in 2 processes (user policy
2026-12-22: ~50% of cores where it genuinely parallelizes; GIL -> processes).
"""
import hashlib
import math
import multiprocessing
import os
import pathlib
import random
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
SLICE = pathlib.Path(os.environ.get("Q_SLICE", str(ROOT / "data" / "gaia_vari" / "ruler50k.tsv")))
OUTMD = pathlib.Path(os.environ.get("Q_OUT", str(ROOT / "results" / "gaia_vari" / "anatomy_lpv.md")))
SPLIT_SEED = 20261222
LABEL = "in_vari_long_period_variable"

import q_gaia_ladder as L  # reuse proven loader constants? no - reuse model code only
# (loader duplicated below deliberately: the ladder's loader is inside main())


def load():
    raw = SLICE.read_text().splitlines()
    lines = [l for l in raw if "\t" in l]
    head = lines[0].split("\t")
    label_i = head.index(LABEL)
    fcols = [i for i, h in enumerate(head)
             if not h.startswith("in_vari_") and h not in ("source_id", "solution_id")]
    rows = []
    for l in lines[1:]:
        c = l.split("\t")
        try:
            feats = [0.0 if (v in ("", "\\N", "NULL") or set(v) <= {"-"}) else float(v)
                     for v in (c[i] for i in fcols)]
        except ValueError:
            continue
        sid = c[head.index("source_id")]
        lab = 1 if c[label_i] == "true" else 0
        rows.append((sid, feats, lab))
    gm, bm, rm = (head.index("mean_mag_g_fov"), head.index("mean_mag_bp"),
                  head.index("mean_mag_rp"))
    out = []
    for sid, f, lab in rows:
        g, bp, rp = f[fcols.index(gm)], f[fcols.index(bm)], f[fcols.index(rm)]
        out.append((sid, f + [g - bp, bp - rp], lab))
    return out


def _fit(spec):
    """spec: dict with train idx subset + boost params; returns (name, ap, scores)."""
    rows, tr_idx, te_idx, params, name = spec
    Xtr = [rows[i][1] for i in tr_idx]
    ytr = [rows[i][2] for i in tr_idx]
    trees = L.boost(Xtr, ytr, **params)
    Xte = [rows[i][1] for i in te_idx]
    yte = [rows[i][2] for i in te_idx]
    s = [sum(L.predict(t, x) for t in trees) for x in Xte]
    ap = L.average_precision(sorted(range(len(yte)), key=lambda i: -s[i]), yte)
    return name, ap, s


def main():
    t0 = time.perf_counter()
    rows = load()
    half = lambda sid: int(hashlib.md5(f"{sid}:{SPLIT_SEED}".encode()).hexdigest()[:8], 16) % 2
    tr_idx = [i for i, r in enumerate(rows) if half(r[0]) == 0]
    te_idx = [i for i, r in enumerate(rows) if half(r[0]) == 1]
    rng = random.Random(3)
    idx = tr_idx[:]
    rng.shuffle(idx)
    sub = idx[:L.MAX_TRAIN]
    print(f"rows {len(rows)} train {len(tr_idx)} test {len(te_idx)}", flush=True)

    specs = [
        (rows, sub, te_idx, dict(n_est=60, lr=0.10, max_depth=5, min_samp=40, seed=5), "A_ladder"),
        (rows, tr_idx, te_idx, dict(n_est=150, lr=0.08, max_depth=6, min_samp=25, seed=9), "C_deep"),
    ]
    with multiprocessing.Pool(2) as pool:
        fits = pool.map(_fit, specs)
    res = {name: (ap, s) for name, ap, s in fits}
    for name, ap, s in fits:
        print(name, f"AP {ap:.4f}  ({time.perf_counter()-t0:.0f}s)", flush=True)

    # ---------- anatomy on model A (ladder-recipe), the level a champion starts near
    yte = [rows[i][2] for i in te_idx]
    sA = res["A_ladder"][1]
    order = sorted(range(len(yte)), key=lambda i: -sA[i])
    npos = sum(yte)
    tp = fp = 0
    first_fp_rank = {}
    for rank, i in enumerate(order, 1):
        if yte[i]:
            tp += 1
        else:
            fp += 1
            first_fp_rank.setdefault(fp, rank)
    # misses = LPV test rows ranked WORSE than rank 400 (slice by rank, not by
    # TP count - the q11 version sliced [tp_list][400:] which is vacuously empty
    # whenever positives <= 400; q12 correction 2026-12-22)
    tp_ranked = [i for i in order if yte[i]]
    misses = []
    for rank, i in enumerate(order, 1):
        if yte[i] and rank > 400:
            misses.append((rank, i))
    # FP = non-LPV ranked in top 400
    fakes = [i for i in order if not yte[i]][:400]
    prec400 = sum(1 for i in order[:400] if yte[i]) / 400

    # contradiction probe: z-scored feature space, 5-NN of each missed LPV among
    # TRAIN non-LPVs, and of each top FP among TRAIN LPVs. If the neighborhood
    # agrees with the model (not the label), the label contradicts the features.
    allf = [r[1] for r in rows]
    nfeat = len(allf[0])
    mu = [sum(f[j] for f in allf) / len(allf) for j in range(nfeat)]
    sd = [max(math.sqrt(sum((f[j] - mu[j]) ** 2 for f in allf) / len(allf)), 1e-9)
          for j in range(nfeat)]
    z = lambda f: [(v - mu[j]) / sd[j] for j, v in enumerate(f)]
    trA = [z(rows[i][1]) for i in tr_idx if rows[i][2] == 0]   # train non-LPVs
    trB = [z(rows[i][1]) for i in tr_idx if rows[i][2] == 1]   # train LPVs

    def nn_frac(qfeat, poolf, topk=5):
        q = z(qfeat)
        d = []
        for f in poolf:
            s = 0.0
            for j in range(nfeat):
                dv = q[j] - f[j]
                s += dv * dv
            d.append(s)
        d.sort()
        return d  # squared distances to nearest pool members

    # typical same-label NN distance (sanity baseline): 20 random LPVs vs train LPVs
    samp = random.Random(4).sample([i for i in te_idx if rows[i][2] == 1], 20)
    base_pos = sorted(nn_frac(rows[i][1], trB)[0] for i in samp)
    samp2 = random.Random(5).sample([i for i in te_idx if rows[i][2] == 0], 20)
    base_neg = sorted(nn_frac(rows[i][1], trA)[0] for i in samp2)
    med_pos, med_neg = base_pos[len(base_pos)//2], base_neg[len(base_neg)//2]

    def contrad(i, poolf, med):
        # fraction of the 5 nearest opposite-label neighbors CLOSER than the
        # typical same-label NN distance: high => label contradicts features
        d = nn_frac(rows[i][1], poolf)[:5]
        return sum(1 for x in d if x < med) / 5.0

    miss_contra = sum(contrad(i, trA, med_pos) for _, i in misses[:300]) / max(1, len(misses[:300]))
    miss_ranks = [r for r, _ in misses]
    fake_contra = sum(contrad(i, trB, med_neg) for i in fakes[:300]) / max(1, len(fakes[:300]))

    md = ["# Gaia LPV error anatomy (author side, ruler50k, split seed %d)\n" % SPLIT_SEED,
          f"model A = ladder recipe (60 trees d5): AP {res['A_ladder'][0]:.4f}; "
          f"model C = deep probe (150 trees d6, full train): AP {res['C_deep'][0]:.4f}.",
          f"\nprecision@400 = {prec400:.3f}; first FP at ranks "
          + ", ".join(str(first_fp_rank[k]) for k in (1, 5, 25, 100, 200) if k in first_fp_rank),
          f"\nmissed LPVs (rank>400): {len(misses)}"
          + (f" (rank median {sorted(miss_ranks)[len(miss_ranks)//2]}, max {max(miss_ranks)})"
             if miss_ranks else "")
          + f"; top-400 FPs (non-LPV ranked high): {len(fakes)}",
          f"\ncontradiction score (fraction of 5 nearest OPPOSITE-label neighbors "
          f"closer than typical same-label NN; 0 = label-safe, 1 = label contradicted):",
          f"- missed LPVs vs train non-LPVs: mean {miss_contra:.3f}",
          f"- top FPs vs train LPVs: mean {fake_contra:.3f}",
          f"\ntypical NN^2 distances: LPV->LPV median {med_pos:.1f}, nonLPV->nonLPV median {med_neg:.1f}",
          "\nReading: high contradiction scores mean the residual is label noise or "
          "feature-insufficiency (the sdssq anatomy pattern that closed that arc); "
          "low scores mean the model misses are findable structure. C vs A shows "
          "what brute force on the SAME features buys.",
          f"\nGenerated {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}, "
          f"{time.perf_counter()-t0:.0f}s."]
    OUTMD.parent.mkdir(parents=True, exist_ok=True)
    OUTMD.write_text("\n".join(md) + "\n")
    print("wrote", OUTMD)


if __name__ == "__main__":
    main()
