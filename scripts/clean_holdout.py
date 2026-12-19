#!/usr/bin/env python3
"""Clean-holdout transfer test for the DR4 ladder (E1).

Every verifier's feedback in the whole program was computed from the
TEST half of a split: goal 3 used seed 20261220 (DR2 labels), goals 4-8
used seed 20261221 (DR4 labels). A star in the TRAIN half of BOTH
splits has had its label enter ZERO verifier feedbacks, across every
session, for every artifact ever selected. This script grades the four
historic detectors on exactly that intersection, DR4 labels, plus a
bootstrap CI, and contrasts with the historical test-half numbers.

Validity gate: grading results/night3/best/rank.py through goal 3's
verifier reproduces 0.922734 exactly (re-checked 2026-12-19), proving
current series.csv bytes equal the goal-3-era bytes, so both historical
splits are exactly reconstructable.

Caveat (stated honestly): the arm-D RECIPE's structure was chosen by
the author using pool-wide label measurements (scripts/ensemble_check.py
uses the full test split). The holdout tests what the LOOP produced from
the disclosed recipe against labels no loop feedback ever saw - not
freedom of the disclosure itself from author-side label contact.
"""
import hashlib
import importlib.util
import pathlib
import random

ROOT = pathlib.Path(__file__).resolve().parents[1]


def load_mod(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def tagged_pool(vmod, label_cols):
    """Mirror load_pool() but keep source_ids. label_cols = (pf, p1)."""
    mode = {}
    with vmod.MODES.open() as f:
        for r in vmod.csv_rows(f):
            pf, p1 = r[label_cols[0]].strip(), r[label_cols[1]].strip()
            if pf and p1:
                continue
            if pf:
                mode[r["dr1_source_id"]] = 0
            elif p1:
                mode[r["dr1_source_id"]] = 1
    per = {}
    with vmod.SERIES.open() as f:
        for r in vmod.csv_rows(f):
            if r["rejected_by_variability_processing"].strip().lower() == "true":
                continue
            try:
                flux, ferr = float(r["g_flux"]), float(r["g_flux_error"])
            except ValueError:
                continue
            if flux <= 0 or ferr <= 0:
                continue
            per.setdefault(r["source_id"], []).append(
                (float(r["observation_time"]), float(r["g_magnitude"]),
                 1.0857 * ferr / flux))
    pool = []
    for sid in sorted(per):
        if sid not in mode:
            continue
        pts = sorted(per[sid])
        if len(pts) >= vmod.MIN_EPOCHS:
            t0 = pts[0][0]
            pool.append((sid,
                         [p[0] - t0 for p in pts],
                         [p[1] for p in pts],
                         [p[2] for p in pts],
                         mode[sid]))
    return pool


def main():
    g3 = load_mod("g3", ROOT / "goals/rrlyrae-modes/checks/verify.py")
    g4 = load_mod("g4", ROOT / "goals/rrlyrae-modes-dr4-fuse/checks/verify.py")

    def split_sids(vmod, pool):
        mix = int(hashlib.md5(vmod.SERIES.read_bytes()).hexdigest()[:12], 16)
        ids = list(range(len(pool)))
        rng = random.Random(vmod.SEED_SPLIT ^ mix)
        rng.shuffle(ids)
        half = len(ids) // 2
        return ({pool[i][0] for i in sorted(ids[:half])},
                {pool[i][0] for i in sorted(ids[half:])})

    # pools with sids (rebuild mirrors; labels differ so pools differ)
    p3 = tagged_pool(g3, ("pf", "p1_o"))
    p4 = tagged_pool(g4, ("dr4_pf", "dr4_p1_o"))
    tr3, te3 = split_sids(g3, p3)
    tr4, te4 = split_sids(g4, p4)
    hold = tr3 & tr4  # labels NEVER in any verifier feedback
    print(f"goal3 pool={len(p3)} test={len(te3)}; goal4 pool={len(p4)} "
          f"test={len(te4)}; CLEAN HOLDOUT={len(hold)}")

    # holdout curves + labels from the g4 pool ordering
    art = [p for p in p4 if p[0] in hold]
    art.sort(key=lambda x: x[0])
    te = [list(p[1:4]) for p in art]        # (t, g, errs) lists, as verifiers pass
    y = [p[4] for p in art]
    print(f"holdout n={len(te)} RRc prevalence={sum(y)/len(y):.4f}")

    # deployment train = g4's train-half curves (labels stripped; same as
    # every historical grading call)
    train_full = [list(p[1:4]) for p in
                  (p4[i] for i in range(len(p4)) if p4[i][0] in tr4)]

    # cross-check historical numbers on g4.test
    tr_hist, te_hist, y_hist = g4.load_split()

    def ap(order, yy):
        n_rel = sum(yy)
        tp = tot = 0.0
        for k, i in enumerate(order, 1):
            if yy[i] == 1:
                tp += 1
                tot += tp / k
        return tot / n_rel

    def boot(scores, yy, B=1000, seed=20261219):
        rng = random.Random(seed)
        vals = []
        for _ in range(B):
            rs = [rng.randrange(len(yy)) for _ in yy]
            yr = [yy[i] for i in rs]
            sc = [scores[i] for i in rs]
            order = sorted(range(len(yr)), key=lambda i: sc[i], reverse=True)
            vals.append(ap(order, yr))
        vals.sort()
        m = sum(vals) / len(vals)
        sd = (sum((x - m) ** 2 for x in vals) / (len(vals) - 1)) ** 0.5
        return sd, vals[int(0.025 * (len(vals) - 1))], vals[int(0.975 * (len(vals) - 1))]

    ARTIFACTS = [
        ("hand reference", ROOT / "reference/reference_mode.py"),
        ("night-3 champion", ROOT / "results/night3/best/rank.py"),
        ("night-6 attractor (B)", ROOT / "results/night6/best/rank.py"),
        ("night-8 fused (D)", ROOT / "results/night8/best/rank.py"),
    ]
    print(f"\n{'artifact':22s} {'holdout AP':>10s} {'95% CI':>18s} "
          f"{'g4.test AP':>10s}  n_hold/n_test")
    for name, path in ARTIFACTS:
        ns = {}
        exec(path.read_text(encoding="utf-8"), ns)
        rank = ns["rank"]
        o_hold = rank(train_full, te)
        o_test = rank(tr_hist, te_hist)
        ap_hold = ap(o_hold, y)
        ap_test = ap(o_test, y_hist)
        pos = [0] * len(te)
        for k, i in enumerate(o_hold):
            pos[i] = -k
        sd, lo, hi = boot(pos, y)
        print(f"{name:22s} {ap_hold:10.4f} [{lo:.4f}, {hi:.4f}] {ap_test:10.4f}"
              f"   {len(te)}/{len(te_hist)}")


if __name__ == "__main__":
    main()
