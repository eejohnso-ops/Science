#!/usr/bin/env python3
"""E1b/E2 holdout grading with BOTH deployment call shapes + paired
bootstraps (round-3 finding 4: the call shape changes pairings; record
must state which shape produced which number).

Shapes on a graded half H:
  self  : rank(H, H)          - fit set == graded set (self-overlap)
  disjoint: rank(other-half, H) - fit set disjoint from graded set
Historical verifier grading is always disjoint (train vs test halves).

Writes the tables to stdout; run: python3 scripts/holdout_bothsides.py
"""
import hashlib
import importlib.util
import pathlib
import random

ROOT = pathlib.Path(__file__).resolve().parents[1]


def lm(name, path):
    s = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


def ap(order, yy):
    nr = sum(yy)
    tp = tot = 0.0
    for k, i in enumerate(order, 1):
        if yy[i] == 1:
            tp += 1
            tot += tp / k
    return tot / nr


def pos(order, n):
    p = [0] * n
    for k, i in enumerate(order):
        p[i] = -k
    return p


def paired(pa, pb, y, B=1000, seed=20261220):
    rng = random.Random(seed)
    d = []
    for _ in range(B):
        rs = [rng.randrange(len(y)) for _ in y]
        yr = [y[i] for i in rs]
        vals = {}
        for nm, p in (("a", pa), ("b", pb)):
            s = [p[i] for i in rs]
            vals[nm] = ap(sorted(range(len(yr)), key=lambda i: s[i],
                                 reverse=True), yr)
        d.append(vals["a"] - vals["b"])
    d.sort()
    return sum(d) / len(d), d[int(0.025 * (B - 1))], d[int(0.975 * (B - 1))]


def run_split(vmod_path, art_specs, label):
    v = lm("v", vmod_path)
    ch = lm("ch", ROOT / "scripts/clean_holdout.py")
    pool = ch.tagged_pool(v, ("dr4_pf", "dr4_p1_o"))
    tr_hist, te_hist, y_hist = v.load_split()
    mix = int(hashlib.md5(v.SERIES.read_bytes()).hexdigest()[:12], 16)
    ids = list(range(len(pool)))
    rng = random.Random(v.SEED_SPLIT ^ mix)
    rng.shuffle(ids)
    tr = {pool[i][0] for i in sorted(ids[:len(ids) // 2])}
    clean = sorted([p for p in pool if p[0] in tr], key=lambda x: x[0])
    te_c = [list(p[1:4]) for p in clean]
    y_c = [p[4] for p in clean]
    train_curves = te_c  # same set, label-stripped
    test_curves = te_hist
    print(f"\n=== {label}: seed {v.SEED_SPLIT}, test n={len(te_hist)} "
          f"prev={sum(y_hist)/len(y_hist):.4f} | clean n={len(te_c)} "
          f"prev={sum(y_c)/len(y_c):.4f} ===")
    POS = {}
    for nm, path in art_specs:
        src = pathlib.Path(path).read_text()
        ns = {}
        exec(src, ns)
        o_dis = ns["rank"](train_curves, test_curves)      # historical shape
        o_self = ns["rank"](train_curves, te_c)            # self-overlap
        o_disj = ns["rank"](test_curves, te_c)             # disjoint on clean
        POS[nm] = (pos(o_self, len(te_c)), pos(o_disj, len(te_c)),
                   pos(o_dis, len(te_hist)))
        print(f"{nm:10s} test-half {ap(o_dis, y_hist):.6f} | clean self "
              f"{ap(o_self, y_c):.6f} | clean disjoint {ap(o_disj, y_c):.6f}")
    pairs = [("D", "A"), ("B", "A"), ("D", "B")]
    for a, b in pairs:
        if a in POS and b in POS:
            m, lo, hi = paired(POS[a][0], POS[b][0], y_c)
            m2, lo2, hi2 = paired(POS[a][1], POS[b][1], y_c)
            print(f"paired {a}-{b} clean self-overlap: {m:+.4f} "
                  f"[{lo:+.4f}, {hi:+.4f}]")
            print(f"paired {a}-{b} clean disjoint     : {m2:+.4f} "
                  f"[{lo2:+.4f}, {hi2:+.4f}]")
    return pool, tr, mix, v


def main():
    xmD = ROOT / "results/xmodel/best_d/rank.py"
    xmA = ROOT / "results/xmodel/best_a/rank.py"
    n6 = ROOT / "results/night6/best/rank.py"
    n8 = ROOT / "results/night8/best/rank.py"
    ref = ROOT / "reference/reference_mode.py"
    # E2 split (20261222): xmodel D/A + historical B/author-D/reference
    run_split(ROOT / "goals/rrlyrae-xmodel-d/checks/verify.py",
              [("D", xmD), ("A", xmA), ("B", n6), ("authD", n8),
               ("ref", ref)],
              "E2 split")
    # E1b split (20261221): historical pairings, both shapes
    v = lm("v2", ROOT / "goals/rrlyrae-modes-dr4-fuse/checks/verify.py")
    ch = lm("ch2", ROOT / "scripts/clean_holdout.py")
    pool = ch.tagged_pool(v, ("dr4_pf", "dr4_p1_o"))
    tr_hist, te_hist, y_hist = v.load_split()
    mix = int(hashlib.md5(v.SERIES.read_bytes()).hexdigest()[:12], 16)
    ids = list(range(len(pool)))
    rng = random.Random(v.SEED_SPLIT ^ mix)
    rng.shuffle(ids)
    tr = {pool[i][0] for i in sorted(ids[:len(ids) // 2])}
    clean = sorted([p for p in pool if p[0] in tr], key=lambda x: x[0])
    te_c = [list(p[1:4]) for p in clean]
    y_c = [p[4] for p in clean]
    print(f"\n=== E1b split: seed {v.SEED_SPLIT} clean n={len(te_c)} ===")
    P = {}
    for nm, path in [("B", n6), ("D", n8), ("ref", ref)]:
        ns = {}
        exec(pathlib.Path(path).read_text(), ns)
        o_self = ns["rank"](te_c, te_c)
        o_disj = ns["rank"](te_hist, te_c)
        P[nm] = (pos(o_self, len(te_c)), pos(o_disj, len(te_c)))
        print(f"{nm:5s} clean self {ap(o_self, y_c):.6f} | clean disjoint "
              f"{ap(o_disj, y_c):.6f}")
    for a, b in [("D", "B"), ("B", "ref")]:
        m, lo, hi = paired(P[a][0], P[b][0], y_c)
        m2, lo2, hi2 = paired(P[a][1], P[b][1], y_c)
        print(f"paired {a}-{b} clean self-overlap: {m:+.4f} [{lo:+.4f}, "
              f"{hi:+.4f}]")
        print(f"paired {a}-{b} clean disjoint     : {m2:+.4f} [{lo2:+.4f}, "
              f"{hi2:+.4f}]")
    # ancestor-exposure census (round-3 finding 3): how many E1b clean
    # stars were in the goal-3 (20261220) TEST half?
    g3 = lm("g3", ROOT / "goals/rrlyrae-modes/checks/verify.py")
    p3 = ch.tagged_pool(g3, ("pf", "p1_o"))
    mix3 = int(hashlib.md5(g3.SERIES.read_bytes()).hexdigest()[:12], 16)
    ids3 = list(range(len(p3)))
    r3 = random.Random(g3.SEED_SPLIT ^ mix3)
    r3.shuffle(ids3)
    te3 = {p3[i][0] for i in sorted(ids3[len(ids3) // 2:])}
    inter = len([x for x in clean if x[0] in te3])
    print(f"\nancestor exposure: {inter}/{len(clean)} "
          f"({inter/len(clean):.1%}) of the E1b clean set were in goal-3's "
          f"test half (DR2-label exposure through the champion lineage)")


if __name__ == "__main__":
    main()
