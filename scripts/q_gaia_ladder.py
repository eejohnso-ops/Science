#!/usr/bin/env python3
"""Q7: author-side ceiling ladder on the Gaia DR3 vari_summary slice.

Decides whether the Gaia variability family is a ruler worth a scored night.
The ladder (random / logistic / boosted - the same stdlib boosting that built
the sdssq reference levels in recipe11_probe.py) is built per near-certain
label family (in_vari_* membership flags), deterministic author split
(md5(source_id + 20261222) - referee split families will be fresh at any
scored launch, per standing rule 5).

THE DECISIVE HONESTY TEST: vari_summary's class flags are themselves
classifier products of the per-band statistics in the same row. If the ladder
boosted-AP saturates (>0.99) the labels are CIRCULAR w.r.t. these features -
the same one-metric-from-ceiling death that killed the planted synthetic
rulers (d14/d15) - and a good Gaia ruler would need features OUTSIDE the
statistics table (epoch photometry: heavy). Verdict rule:
  boosted >= 0.99      -> circular/saturated: NO ruler from this slice
  0.80 < boosted < .99 -> headroom candidate: spread = climbable band
  boosted <= 0.80      -> too hard for reference levels: report, decide

Runtime: boost reuses recipe11's stdlib GBT, subsampled to 25k train rows per
family; single worker, nice'd by the queue. Output: results/gaia_vari/ladder.md.
"""
import hashlib
import math
import multiprocessing
import os
import pathlib
import random
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
# slice/output overridable via env so the same ladder runs on any pinned slice
SLICE = pathlib.Path(os.environ.get("Q_SLICE", str(ROOT / "data" / "gaia_vari" / "slice80k.tsv")))
OUTMD = pathlib.Path(os.environ.get("Q_OUT", str(ROOT / "results" / "gaia_vari" / "ladder.md")))
SPLIT_SEED = 20261222
LABELS = ("in_vari_long_period_variable", "in_vari_eclipsing_binary",
          "in_vari_rotation_modulation", "in_vari_short_timescale",
          "in_vari_rrlyrae", "in_vari_cepheid", "in_vari_ms_oscillator")
MAX_TRAIN = 25000
TRAIN, TEST = [], []   # set by main(); read by fork()-inherited pool workers


# ---------------- stdlib boosting, from scripts/recipe11_probe.py (proven) ----

class Node:
    __slots__ = ("f", "t", "l", "r", "val")

    def __init__(self, val=0.0):
        self.f, self.t, self.l, self.r, self.val = -1, 0.0, None, None, val


def build(X, y, rng, depth, max_depth, min_samp, thresholds):
    n = len(y)
    base = sum(y) / n if n else 0.0
    if depth >= max_depth or n < min_samp:
        return Node(base)
    # FIXED 2026-12-23 (found on the balanced MAST pilot, prevalence 0.5):
    # gain must subtract (sum y)**2/n, not SS=var. The old form left
    # gain = -(unexplained SS) + S^2/n, so at prevalence ~0.5 (S~0) NO split
    # ever beat 0 and every boosted tree was a constant (score flat at
    # -0.51, AP 0.49). At Gaia's 0.014 prevalence S is large and every
    # passing split was chosen identically (both forms differ only by a
    # per-node constant), so archived ladder results are unaffected.
    var = sum(y) * sum(y) / n if n else 0.0
    best_gain, bf, bt = 0.0, -1, 0.0
    for j in range(len(X[0])):
        vals = sorted({x[j] for x in X})
        if len(vals) < 2:
            continue
        cands = [vals[int(q * (len(vals) - 1))] for q in thresholds]
        for t in sorted(set(cands)):
            na = sum(1 for x in X if x[j] < t)
            if na < 5 or na > n - 5:
                continue
            sa = sum(y[q] for q in range(n) if X[q][j] < t)
            gain = sa * sa / na + (sum(y) - sa) ** 2 / (n - na) - var
            if gain > best_gain:
                best_gain, bf, bt = gain, j, t
    if bf < 0:
        return Node(base)
    node = Node()
    node.f, node.t = bf, bt
    Xa, ya, Xb, yb = [], [], [], []
    for q in range(n):
        if X[q][bf] < bt:
            Xa.append(X[q]); ya.append(y[q])
        else:
            Xb.append(X[q]); yb.append(y[q])
    node.l = build(Xa, ya, rng, depth + 1, max_depth, min_samp, thresholds)
    node.r = build(Xb, yb, rng, depth + 1, max_depth, min_samp, thresholds)
    return node


def predict(node, x):
    while node.f >= 0:
        node = node.l if x[node.f] < node.t else node.r
    return node.val


def boost(Xtr, ytr, n_est, lr, max_depth, min_samp, seed):
    rng = random.Random(seed)
    F = [0.0 for _ in ytr]
    trees = []
    for _ in range(n_est):
        # v2 (ladder v1 post-mortem): recipe11's Newton residual (y-p)/p(1-p)
        # diverges at low prevalence and made boosted-AP == prevalence for
        # every Gaia family (sdssq only worked because prevalence was 0.45).
        # Plain logit gradient y - p is the fix.
        p = [1.0 / (1.0 + math.exp(-x if -50 < x < 50 else (50 if x > 0 else -50)))
             for x in F]
        resid = [b - a for a, b in zip(p, ytr)]
        # v2 also widens split candidates: 3 quantiles (recipe11, fine for
        # sdssq's tight features) starve Gaia's wide-spread statistics.
        t = build(Xtr, resid, rng, 0, max_depth, min_samp,
                  (0.1, 0.25, 0.5, 0.75, 0.9))
        trees.append(t)
        for q in range(len(F)):
            F[q] += lr * predict(t, Xtr[q])
    return trees


# ---------------- metrics / logistic ----------------------------------------

def average_precision(order, y):
    tp, s, npos = 0, 0.0, sum(y)
    for k, i in enumerate(order, 1):
        if y[i]:
            tp += 1
            s += tp / k
    return s / npos if npos else 0.0


def logistic(Xtr, ytr, Xte, epochs=15, lr=0.05, seed=7):
    rng = random.Random(seed)
    mu = [0.0] * len(Xtr[0]); sd = [1.0] * len(Xtr[0])
    for x in Xtr:
        for j, v in enumerate(x):
            mu[j] += v
    mu = [m / len(Xtr) for m in mu]
    for x in Xtr:
        for j, v in enumerate(x):
            sd[j] += (v - mu[j]) ** 2
    sd = [math.sqrt(s / len(Xtr)) or 1.0 for s in sd]
    Xtr = [[(v - mu[j]) / sd[j] for j, v in enumerate(x)] for x in Xtr]
    Xte = [[(v - mu[j]) / sd[j] for j, v in enumerate(x)] for x in Xte]
    w = [0.0] * len(Xtr[0]); b = 0.0
    idx = list(range(len(Xtr)))
    for _ in range(epochs):
        rng.shuffle(idx)
        for q in idx:
            x, y = Xtr[q], ytr[q]
            z = b + sum(wj * v for wj, v in zip(w, x))
            p = 1.0 / (1.0 + math.exp(-z if -50 < z < 50 else (50 if z > 0 else -50)))
            g = p - y
            b -= lr * g
            for j in range(len(w)):
                w[j] -= lr * g * x[j]
    return [b + sum(wj * v for wj, v in zip(w, x)) for x in Xte]


# ---------------- slice load -------------------------------------------------

def _family(li):
    """One label family's ladder run; top-level so fork()-context workers can
    pick it. Reads TRAIN/TEST globals (inherited at fork). Seeds are per-family
    constants, so results are identical whether families run serial or parallel."""
    name = LABELS[li]
    ytr = [r[2][li] for r in TRAIN]
    yte = [r[2][li] for r in TEST]
    prev = sum(yte) / len(yte)
    rng = random.Random(1)
    ap_rand = average_precision(sorted(range(len(yte)), key=lambda i: rng.random()), yte)
    Xtr = [r[1] for r in TRAIN]
    Xte = [r[1] for r in TEST]
    s = logistic(Xtr, ytr, Xte)
    ap_log = average_precision(sorted(range(len(yte)), key=lambda i: -s[i]), yte)
    idx = list(range(len(TRAIN)))
    random.Random(3).shuffle(idx)
    sub = idx[:MAX_TRAIN]
    trees = boost([Xtr[i] for i in sub], [ytr[i] for i in sub],
                  n_est=60, lr=0.10, max_depth=5, min_samp=40, seed=5)
    s = [sum(predict(t, x) for t in trees) for x in Xte]
    ap_boost = average_precision(sorted(range(len(yte)), key=lambda i: -s[i]), yte)
    return name, len(yte), prev, ap_rand, ap_log, ap_boost


def main():
    t0 = time.perf_counter()
    raw = SLICE.read_text().splitlines()
    # ESAC TSV result: comment lines, then a "KEY: value" metadata block, THEN
    # the tab-separated header; skip everything until the first tabbed line.
    lines = [l for l in raw if "\t" in l]
    head = lines[0].split("\t")
    icols = [i for i, h in enumerate(head) if h in LABELS]
    # ALL in_vari_* flag columns are labels, never features (the extra ones
    # outside LABELS would otherwise enter the feature matrix: dash-NULLs kill
    # every row, and even as zeros they'd leak other families' labels).
    fcols = [i for i, h in enumerate(head)
             if i not in icols and not head[i].startswith("in_vari_")
             and head[i] not in ("source_id", "solution_id")]
    rows = []
    for l in lines[1:]:
        c = l.split("\t")
        try:
            feats = [0.0 if (v in ("", "\\N", "NULL") or set(v) <= {"-"}) else float(v)
                     for v in (c[i] for i in fcols)]
        except ValueError:
            continue
        sid = c[head.index("source_id")]
        # build the label tuple in LABELS order (icols follows HEAD order -
        # indexing it by LABELS position permutes the labels silently)
        lab = tuple(1 if c[head.index(nm)] == "true" else 0 for nm in LABELS)
        rows.append((sid, feats, lab))
    print(f"slice rows={len(rows)} features={len(fcols)} label_cols={len(icols)}", flush=True)
    # colors from band means as extra features
    gm = head.index("mean_mag_g_fov"); bm = head.index("mean_mag_bp")
    rm = head.index("mean_mag_rp")
    rows2 = []
    for sid, f, lab in rows:
        g = f[fcols.index(gm)]; bp = f[fcols.index(bm)]; rp = f[fcols.index(rm)]
        rows2.append((sid, f + [g - bp, bp - rp], lab))
    rows = rows2
    half = lambda sid: int(hashlib.md5(f"{sid}:{SPLIT_SEED}".encode()).hexdigest()[:8], 16) % 2
    train = [r for r in rows if half(r[0]) == 0]
    test = [r for r in rows if half(r[0]) == 1]
    global TRAIN, TEST
    TRAIN, TEST = train, test          # pool workers inherit these at fork()
    md = ["# Gaia vari_summary ladder v2 (author slice, split seed %d; boost v2 = logit gradient)\n" % SPLIT_SEED,
          f"slice rows {len(rows)}; train {len(train)} / test {len(test)}; "
          f"features {len(rows[0][1])} (per-band stats + 2 color terms).\n",
          "| label family | n_test | prevalence | AP random | AP logistic | AP boosted | verdict |",
          "|---|---|---|---|---|---|---|"]
    # families are independent; the GIL means threads gain nothing, so use
    # processes (user policy 2026-12-22: use up to ~50% of cores where it fits).
    eligible = [li for li in range(len(LABELS))
                if 0.005 < sum(r[2][li] for r in TEST) / len(TEST) < 0.5]
    for li in range(len(LABELS)):
        if li not in eligible:
            prev = sum(r[2][li] for r in TEST) / len(TEST)
            md.append(f"| {LABELS[li]} | {len(TEST)} | {prev:.3f} | skip (prevalence) | | | |")
    nproc = max(1, min(len(eligible), multiprocessing.cpu_count() // 2))
    print(f"families {len(eligible)} across {nproc} processes", flush=True)
    with multiprocessing.Pool(nproc) as pool:
        for name, nte, prev, ap_rand, ap_log, ap_boost in pool.map(_family, eligible):
            if ap_boost >= 0.99:
                verdict = "CIRCULAR/SATURATED - labels derive from these features"
            elif ap_boost > 0.80:
                verdict = f"headroom candidate (spread {ap_boost - prev:.3f})"
            else:
                verdict = "hard: reference levels weak"
            md.append(f"| {name} | {nte} | {prev:.3f} | {ap_rand:.4f} | {ap_log:.4f} | "
                      f"{ap_boost:.4f} | {verdict} |")
            print(name, "prev %.3f rand %.4f log %.4f boost %.4f  (%.0fs)"
                  % (prev, ap_rand, ap_log, ap_boost, time.perf_counter() - t0), flush=True)
    md.append(f"\nGenerated {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}, "
              f"{time.perf_counter()-t0:.0f}s. Slice md5-pinned in data/gaia_vari/MANIFEST.")
    OUTMD.parent.mkdir(parents=True, exist_ok=True)
    OUTMD.write_text("\n".join(md) + "\n")
    print("wrote", OUTMD)


if __name__ == "__main__":
    main()
