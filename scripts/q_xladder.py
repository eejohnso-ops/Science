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
    ap.add_argument("--require-complete", action="store_true",
                    help="keep only rows with NO NaN in any feature (kills "
                         "the PS1 detectability shortcut channel: missing "
                         "bands alone predict LPV at AP ~0.99)")
    a = ap.parse_args()
    skip = [int(v) for v in a.skip_cols.split(",")]
    names, X, y = load(a.tsv, skip)
    if a.require_complete:
        keep = [q for q, x in enumerate(X) if not any(math.isnan(v) for v in x)]
        X = [X[q] for q in keep]
        y = [y[q] for q in keep]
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
    s = fit_scores(Xtr, ytr, Xte)
    full = list(range(len(Xte)))
    # prevalence-0.10 mix: keep all test NEGATIVES, downsample positives
    # (model scores fixed; prevalence changes only the test mix)
    P = [i for i in range(len(yte)) if yte[i]]
    N = [i for i in range(len(yte)) if not yte[i]]
    mix10 = rng.sample(P, min(len(P), len(N) // 9)) + N

    def ap_on(sc, mix):
        # average_precision wants LOCAL indices into the subset label list
        return QL.average_precision(
            sorted(range(len(mix)), key=lambda q: -sc[mix[q]]),
            [yte[i] for i in mix])

    out.append(f"logistic: AP {ap_on(lg, full):.4f} at prevalence "
               f"{sum(yte)/len(yte):.3f}; AP {ap_on(lg, mix10):.4f} at "
               f"prevalence {sum(yte[i] for i in mix10)/len(mix10):.3f}")
    print(out[-1], flush=True)
    out.append(f"boost 60-tree: AP {ap_on(s, full):.4f} at prevalence "
               f"{sum(yte)/len(yte):.3f}; AP {ap_on(s, mix10):.4f} at "
               f"prevalence {sum(yte[i] for i in mix10)/len(mix10):.3f}")
    print(out[-1], flush=True)
    ap_lg10 = ap_on(lg, mix10)
    ap_p10 = max(ap_on(s, mix10), ap_lg10)  # gates judged on the BEST
                                           # hand-reference (headroom logic)
    ap_hi = max(ap_on(lg, full), ap_on(s, full), ap_lg10, ap_on(s, mix10))
    # gates (fixed before the run): judged on the best hand reference AP
    if ap_hi >= 0.99:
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
    dest = ROOT / "results" / "xsurvey" / (
        "xladder_complete.md" if a.require_complete else "xladder.md")
    dest.write_text("\n".join(out) + "\n")
    print(out[-2], "\nwrote", dest)


if __name__ == "__main__":
    main()
