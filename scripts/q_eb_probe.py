#!/usr/bin/env python3
"""Q32: EB gray-zone INSPECTION probe (2026-12-23).

Ladder said boost60 AP 0.6167 at prevalence 0.10 - gray zone (0.60-0.70)
whose pre-committed disposition is "inspect before deciding". DECISION
RULE, pre-committed in FINDINGS BEFORE this probe runs: EB advances to a
scored night iff a hand recipe BEYOND the bare cap-fitting reference -
(b) boosted-300 d7, or (c) engineered-features boost60 (colors, ranges,
std/err ratios) - reaches AP >= 0.70 at prevalence 0.10 (proves the
fixed reference recipe leaves real headroom for engine engineering);
else EB is NO-GO and rung 3 (rrlyrae) is evaluated.

Probe-only: PUBLISHED public seeds (20270310-20270314, already disclosed
as barcal calibration seeds), sealed families untouched. prevalence-0.10
mix mirrors q_xladder: all test negatives kept, positives downsampled.
Training cap 15k mirrors the reference recipes for comparability.
Output results/xsurvey/eb_probe.md. Zero scored asks.
"""
import pathlib
import random
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import q_gaia_ladder as QL

TSV = ROOT / "data" / "gaia_ps1" / "ruler80k_eb.tsv"
OUT = ROOT / "results" / "xsurvey"
SEEDS = [20270310, 20270311, 20270312, 20270313, 20270314]
TRAIN_CAP = 15000
NAN = {"", "-999", "-999.0", "NULL", "null", "NaN"}
# meanobjectview band layout: per-band [mean, err, std, min, max, npt] x5 (g,r,i,z,y)


def engineer(f):
    e = list(f)
    for b in range(5):
        base = b * 6
        e.append(f[base + 4] - f[base + 3])              # amplitude range
        e.append(f[base + 2] / f[base + 1] if f[base + 1] not in NAN and float(f[base + 1]) > 1e-10 else 0.0)
    for b in range(4):                                    # adjacent colors
        e.append(f[b * 6] - f[(b + 1) * 6])
    e.append(f[0] - f[24])                                # g-y
    return e


def load(engineered):
    rows = TSV.read_text().splitlines()[1:]
    pool = []
    for ln in rows:
        p = ln.split("\t")
        feats = p[3:]
        if any(v in NAN for v in feats):
            continue
        f = [float(v) for v in feats]
        pool.append((engineer(f) if engineered else f, int(p[1])))
    return pool


def split(pool, seed):
    ids = list(range(len(pool)))
    rng = random.Random(seed ^ (len(pool) * 7919))
    rng.shuffle(ids)
    half = len(ids) // 2
    train = [pool[i] for i in sorted(ids[:half])]
    test = [pool[i] for i in sorted(ids[half:])]
    neg = [t for t in test if t[1] == 0]
    pos = [t for t in test if t[1] == 1]
    keep = int(len(neg) / 9.0)                            # prevalence 0.10
    pos = random.Random(seed + 1).sample(pos, min(keep, len(pos)))
    mixed = neg + pos
    labels = [t[1] for t in mixed]
    return train, [t[0] for t in mixed], labels


def grade(train, test, y, trees):
    sc = [sum(QL.predict(t, x) for t in trees) for x in test]
    order = sorted(range(len(test)), key=lambda i: -sc[i])
    return QL.average_precision(order, y)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    lines = [f"EB gray-zone probe on {TSV.name} (published seeds, "
             f"prevalence 0.10 mix)", ""]
    for engineered in (False, True):
        pool = load(engineered)
        for seed in SEEDS:
            train, test, y = split(pool, seed)
            idx = list(range(len(train)))
            random.Random(7).shuffle(idx)
            sub = idx[:TRAIN_CAP]
            Xtr = [train[i][0] for i in sub]
            ytr = [train[i][1] for i in sub]
            r = {"seed": seed, "eng": engineered}
            t60 = QL.boost(Xtr, ytr, n_est=60, lr=0.10, max_depth=5,
                           min_samp=40, seed=5)
            r["boost60"] = round(grade(train, test, y, t60), 4)
            t300 = QL.boost(Xtr, ytr, n_est=300, lr=0.10, max_depth=7,
                            min_samp=40, seed=5)
            r["boost300d7"] = round(grade(train, test, y, t300), 4)
            lines.append(f"  eng={int(engineered)} seed={seed}: "
                         f"boost60 {r['boost60']:.4f}  "
                         f"boost300d7 {r['boost300d7']:.4f}")
            print(lines[-1], flush=True)
    txt = "\n".join(lines) + "\n"
    (OUT / "eb_probe.md").write_text(txt)
    print("wrote", OUT / "eb_probe.md")


if __name__ == "__main__":
    main()
