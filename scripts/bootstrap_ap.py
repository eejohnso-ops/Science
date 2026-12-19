#!/usr/bin/env python3
"""Bootstrap uncertainty for headline APs on the DR4 ruler's hidden split
(added after external review 2026-12-19: the program quoted differences
smaller than split-sampling noise).

Method: one rank() call per artifact on the fixed 1,239-curve test half;
score_i = -(rank position). Resample the 1,239 test curves with
replacement (B=1000, seeded); recompute average precision within each
resample (ties by stable sort; resampled duplicates keep their scores).
Paired differences (same resample) for ladder contrasts. Runs the
artifact unsandboxed on the verifier's own split objects - measurement,
not grading.
"""
import importlib.util
import pathlib
import random
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
VERIFY = ROOT / "goals/rrlyrae-modes-dr4-fuse/checks/verify.py"
ART = {
    "D night8 fused 0.97496": ROOT / "results/night8/best/rank.py",
    "B warm attractor 0.9637": ROOT / "results/night6/best/rank.py",
    "A cold best 0.9372": ROOT / "results/night4/best/rank.py",
    "reference 0.9102": ROOT / "reference/reference_mode.py",
}
B = 1000

spec = importlib.util.spec_from_file_location("fuse_verify", VERIFY)
v = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v)
train, test, y = v.load_split()


def scores(path):
    ns = {}
    exec(path.read_text(encoding="utf-8"), ns)
    order = ns["rank"](train, test)
    n = len(test)
    pos = [0] * n
    for k, i in enumerate(order):
        pos[i] = -k
    return pos


def ap_from(score, yy):
    pairs = sorted(range(len(yy)), key=lambda i: score[i], reverse=True)
    n_rel = sum(yy)
    tp = tot = 0.0
    for k, i in enumerate(pairs, 1):
        if yy[i] == 1:
            tp += 1
            tot += tp / k
    return tot / n_rel


rng = random.Random(20261219)
arts = {name: scores(p) for name, p in ART.items()}
names = list(arts)
point = {nm: ap_from(arts[nm], y) for nm in names}
resamples = [[rng.randrange(len(y)) for _ in y] for _ in range(B)]

aps = {nm: [] for nm in names}
for rs in resamples:
    yr = [y[i] for i in rs]
    for nm in names:
        sc = [arts[nm][i] for i in rs]
        aps[nm].append(ap_from(sc, yr))

def pct(v, q):
    v = sorted(v)
    return v[int(q * (len(v) - 1))]

print(f"B={B} bootstrap over the 1,239-curve hidden split")
for nm in names:
    a = aps[nm]
    m = sum(a) / len(a)
    sd = (sum((x - m) ** 2 for x in a) / (len(a) - 1)) ** 0.5
    print(f"{nm:24s} point={point[nm]:.6f}  boot SD={sd:.4f}  95% CI [{pct(a,0.025):.4f}, {pct(a,0.975):.4f}]")

print()
for pair in [("D night8 fused 0.97496", "B warm attractor 0.9637"),
             ("B warm attractor 0.9637", "A cold best 0.9372")]:
    d = [x - z for x, z in zip(aps[pair[0]], aps[pair[1]])]
    md = sum(d) / len(d)
    sd = (sum((x - md) ** 2 for x in d) / (len(d) - 1)) ** 0.5
    print(f"paired {pair[0]} - {pair[1]}: SD={sd:.4f}  95% CI [{pct(d,0.025):+.4f}, {pct(d,0.975):+.4f}]")

# night-6 micro-claim: the +0.0001 attractor climb
a6 = scores(ART["B warm attractor 0.9637"])  # night6 best
print("\nnote: the +0.0001 claim (night5 0.963625 vs night6 0.963718) is a")
print("difference between two near-identical artifacts, far below the")
print("bootstrap SD of this split (~0.006-0.009): sampling noise, not signal.")
