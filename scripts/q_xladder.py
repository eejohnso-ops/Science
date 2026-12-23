#!/usr/bin/env python3
"""Q19: feature-space ladder gate for ANY label x feature TSV (2026-12-23).

Generalizes the q_gaia_ladder machinery to arbitrary tables (used first on
data/gaia_ps1/pilot40k.tsv: label=Gaia LPV flag, features=PS1 mean-stack
light statistics). Pre-registration discipline for this PROBE (it is not a
scored night): gates fixed BEFORE running -
  reference boost AP at ~0.10 prevalence in [0.70, 0.92]  -> GO (headroom
    band: learnable but not saturated);
  boost AP >= 0.99 at ANY prevalence                     -> saturation-dead
    (label leaks through the feature instrument);
  boost AP < 0.60 at 0.10 prevalence                     -> features too
    thin (feature-insufficiency, the gaia-lpv-2 lesson inverted).
NaN sentinels (-999 or blank) -> train-median impute + per-feature missing
indicator when the missing rate is in (0.5%, 50%).
Prints ladder A-equivalent (60-tree boost) + logistic reference at both
full and 0.10-prevalence subsampled splits; writes results/xsurvey/
xladder.md. Consumes ZERO scored asks.
"""
import argparse
import math
import pathlib
import random
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import q_gaia_ladder as QL

NANISH = {"", "-999", "-999.0", "NULL", "null", "NaN"}


def load(tsv, skip_cols):
    with open(tsv) as f:
        head = f.readline().rstrip("\n").split("\t")
        rows = [l.rstrip("\n").split("\t") for l in f if l.strip()]
    keep = [j for j in range(len(head)) if j not in skip_cols]
    names = [head[j] for j in keep]
    lab_col = 1
    X, y = [], []
    for r in rows:
        if len(r) != len(head):
            continue
        feats = []
        for j in keep:
            v = r[j].strip()
            feats.append(float(v) if v not in NANISH else float("nan"))
        X.append(feats)
        y.append(int(r[lab_col]))
    return names, X, y


def prep(Xtr, Xte):
    """median impute + missing indicators; drop constant cols."""
    F = len(Xtr[0])
    med, miss = [], []
    for j in range(F):
        vals = sorted(x[j] for x in Xtr if not math.isnan(x[j]))
        rate = 1.0 - len(vals) / len(Xtr)
        med.append(vals[len(vals) // 2] if vals else 0.0)
        miss.append(0.005 < rate < 0.5)
    def tx(x):
        out = [med[j] if math.isnan(v) else v for j, v in enumerate(x)]
        out += [1.0 if math.isnan(v) else 0.0
                for j, v in enumerate(x) if miss[j]]
        return out
    return [tx(x) for x in Xtr], [tx(x) for x in Xte]


def fit_scores(Xtr, ytr, Xte, seed=5, n_est=60):
    idx = list(range(len(Xtr)))
    random.Random(3).shuffle(idx)
    sub = idx[:QL.MAX_TRAIN]
    trees = QL.boost([Xtr[i] for i in sub], [ytr[i] for i in sub],
                     n_est=n_est, lr=0.10, max_depth=5, min_samp=40, seed=seed)
    return [sum(QL.predict(t, x) for t in trees) for x in Xte]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tsv", default=str(ROOT / "data" / "gaia_ps1" / "pilot40k.tsv"))
    ap.add_argument("--skip-cols", default="0,1,2",
                    help="comma list of 0-based col indices NOT features "
                         "(default source_id,label,oid)")
    ap.add_argument("--seed", type=int, default=20261223,
                    help="split seed (PUBLIC probe seed - never usable sealed)")
    a = ap.parse_args()
    skip = [int(v) for v in a.skip_cols.split(",")]
    names, X, y = load(a.tsv, skip)
    n, pos = len(X), sum(y)
    print(f"{a.tsv}: {n} rows, {pos} positives "
          f"(prevalence {pos/n:.4f}), {len(names)} feature cols")
    rng = random.Random(a.seed)
    idx = list(range(n))
    rng.shuffle(idx)
    half = n // 2
    tri, tes = idx[:half], idx[half:]
    Xtr, Xte = prep([X[i] for i in tri], [X[i] for i in tes])
    ytr, yte = [y[i] for i in tri], [y[i] for i in tes]

    out = [f"# ladder gate: {pathlib.Path(a.tsv).name} (seed {a.seed})\n",
           f"rows {n} pos {pos} prevalence {pos/n:.4f}; "
           f"features {len(Xtr[0])} (after indicators)"]
    t0 = time.perf_counter()
    lg = QL.logistic(Xtr, ytr, Xte)
    order = sorted(range(len(Xte)), key=lambda i: -lg[i])
    ap_lg = QL.average_precision(order, yte)
    out.append(f"logistic reference: AP {ap_lg:.4f} (prevalence {sum(yte)/len(yte):.3f})")
    print(out[-1], flush=True)
    s = fit_scores(Xtr, ytr, Xte)
    order = sorted(range(len(Xte)), key=lambda i: -s[i])
    ap_full = QL.average_precision(order, yte)
    out.append(f"boost 60-tree: AP {ap_full:.4f} at prevalence {sum(yte)/len(yte):.3f}")
    print(out[-1], flush=True)
    # prevalence-0.10 view: keep all test positives, downsample test negatives
    # (same model scores - prevalence changes only the test mix)
    P = [i for i in range(len(yte)) if yte[i]]
    N = [i for i in range(len(yte)) if not yte[i]]
    k = min(len(N), 9 * max(1, len(P)))
    sub = P + rng.sample(N, k)
    ysub = [yte[i] for i in sub]
    order = sorted(sub, key=lambda i: -s[i])
    ap_p10 = QL.average_precision(order, ysub)
    out.append(f"boost same model, prevalence {sum(ysub)/len(ysub):.3f} "
               f"test mix: AP {ap_p10:.4f}")
    print(out[-1], flush=True)
    # gates (fixed above, evaluated on the 0.10-prevalence number)
    if max(ap_full, ap_p10) >= 0.99:
        verdict = "SATURATION-DEAD (feature instrument leaks the label)"
    elif 0.70 <= ap_p10 <= 0.92:
        verdict = "GO band: learnable, not saturated"
    elif ap_p10 > 0.92:
        verdict = "ABOVE band: high but not saturated - treat as GO with " \
                  "saturation risk flagged; feature-sufficiency probe before scoring"
    else:
        verdict = "BELOW band (0.60 floor): features too thin" if ap_p10 < 0.60 \
            else "gray zone 0.60-0.70: inspect before deciding"
    out.append(f"\nVERDICT: {verdict}")
    out.append(f"({time.perf_counter()-t0:.0f}s; zero scored asks; "
               "split seed is PUBLIC - sealed families come only with a "
               "pre-registered goal)")
    dest = ROOT / "results" / "xsurvey" / "xladder.md"
    dest.write_text("\n".join(out) + "\n")
    print(out[-2], "\nwrote", dest)


if __name__ == "__main__":
    main()
