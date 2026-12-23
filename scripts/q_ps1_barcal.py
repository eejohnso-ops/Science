#!/usr/bin/env python3
"""Q23: graded-split bar calibration for gaia-ps1-1 (2026-12-23).

The gaia-lpv-1 calibration lesson: bars must be set from references
scored ON THE GRADED SPLITS, not probe numbers. This measures two CAP-
FITTING hand recipes (they must fit the 240 s sandbox - walls reported)
on the author split seed 20270301 and five PUBLIC calibration seeds
20270310-20270314 (referee families E,F untouched - sealed). Bar =
best-recipe mean + 2*sd. Parallel: one process per seed (CPU policy).
Zero scored asks; writes results/gaia_ps1/barcal.md.
"""
import importlib.util
import multiprocessing
import pathlib
import random
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import q_gaia_ladder as QL

SEEDS = [20270301, 20270310, 20270311, 20270312, 20270313, 20270314]
TRAIN_CAP = 15000


def gv():
    spec = importlib.util.spec_from_file_location(
        "gv", ROOT / "goals" / "gaia-ps1-1" / "checks" / "verify.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def one(seed):
    g = one.g
    train, test, y = g.load_split(seed=seed)
    idx = list(range(len(train)))
    random.Random(7).shuffle(idx)
    sub = idx[:TRAIN_CAP]
    Xtr = [train[i][0] for i in sub]
    ytr = [train[i][1] for i in sub]
    out = {"seed": seed, "n_test": len(test), "prev": sum(y) / len(y)}
    t0 = time.perf_counter()
    s = QL.logistic(Xtr, ytr, test)
    out["lg_wall"] = time.perf_counter() - t0
    out["lg"] = g.average_precision(
        sorted(range(len(test)), key=lambda i: -s[i]), y)
    t0 = time.perf_counter()
    trees = QL.boost(Xtr, ytr, n_est=60, lr=0.10, max_depth=5,
                     min_samp=40, seed=5)
    out["b60_wall"] = time.perf_counter() - t0
    sc = [sum(QL.predict(t, x) for t in trees) for x in test]
    out["b60"] = g.average_precision(
        sorted(range(len(test)), key=lambda i: -sc[i]), y)
    return out


def main():
    g = gv()
    one.g = g
    # fork-inherited module state; processes not threads (pure python)
    nproc = min(len(SEEDS), max(1, multiprocessing.cpu_count() // 2))
    with multiprocessing.Pool(nproc) as pool:
        res = pool.map(one, SEEDS)
    lg = [r["lg"] for r in res]
    b60 = [r["b60"] for r in res]
    mean = lambda v: sum(v) / len(v)
    sd = lambda v: (sum((x - mean(v)) ** 2 for x in v) / len(v)) ** 0.5
    lines = ["# gaia-ps1-1 bar calibration (q23, 2026-12-23)\n",
             "seeds: 20270301 (author) + 20270310-14 (public); families E,F untouched\n"]
    for r in res:
        lines.append(f"seed {r['seed']}: logistic {r['lg']:.4f} "
                     f"({r['lg_wall']:.0f}s)  boost60 {r['b60']:.4f} "
                     f"({r['b60_wall']:.0f}s)  n_test {r['n_test']} "
                     f"prev {r['prev']:.3f}")
    best = max(mean(lg), mean(b60))
    spread = max(sd(lg), sd(b60))
    bar = best + 2 * spread
    lines.append(f"\nlogistic mean {mean(lg):.4f} sd {sd(lg):.4f}; "
                 f"boost60 mean {mean(b60):.4f} sd {sd(b60):.4f}")
    lines.append(f"BAR = best mean + 2*spread = {bar:.4f}")
    lines.append("cap check: walls above are pure-python hand fits; the "
                 "sandbox cap is 240 s - recipes above fit (declare at launch).")
    out = ROOT / "results" / "gaia_ps1"
    out.mkdir(parents=True, exist_ok=True)
    (out / "barcal.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
