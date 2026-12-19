#!/usr/bin/env python3
"""Human-review pre-screen of the night-3 champion's disagreements with the
DR2 RR Lyrae mode labels (and of RRc stars it ranked low).

For each disagreement we combine:
  - DR2 catalog value+error of the mode period (pf for RRab, p1_o for RRc);
    real asteroseismology puts RRab fundamental periods at ~0.40-0.75 d and
    RRc first-overtone periods at ~0.26-0.50 d, so a label whose period
    sits in the wrong regime is independently suspect;
  - data quality of OUR curves (epochs, median photometric error): DR2 and
    our calls are both weaker on noisy/short series;
  - the magnitude moments (skew/kurt) that carry mode shape at random phase.

Output: results/night3/disagreements_review.csv with a tier per case:
  LABEL_SUSPECT   period regime AND moments both side with the model
  LIKELY_MODEL    data quality or period regime side with DR2
  AMBIGUOUS       mixed evidence
and results/night3/missed_rrc.csv (DR2 RRc ranked below the prior budget -
the reverse shortlist: model misses, possibly high-error/blazhko cases).
"""
import csv
import hashlib
import math
import os
import random
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
                + "/goals/rrlyrae-modes/checks")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import verify  # noqa: E402  (goal verifier, used as the loader)

ROOT = verify.GOAL_DIR.parent.parent
MODES_CSV = ROOT / "data/gaia/rrlyrae_modes.csv"
OUT_DIR = ROOT / "results/night3"

# asteroseismology period regimes (Galactic field RR Lyrae, literature-typical)
RRAB_LO, RRAB_HI = 0.40, 0.78
RRC_LO, RRC_HI = 0.24, 0.52


def pool_with_ids():
    mode = {}
    with verify.MODES.open() as f:
        for r in verify.csv_rows(f):
            pf, p1 = r["pf"].strip(), r["p1_o"].strip()
            if pf and p1:
                continue
            if pf:
                mode[r["dr1_source_id"]] = (0, float(pf), float(r["pf_error"]))
            elif p1:
                mode[r["dr1_source_id"]] = (1, float(p1), float(r["p1_o_error"]))
    per = {}
    with verify.SERIES.open() as f:
        for r in verify.csv_rows(f):
            if r["rejected_by_variability_processing"].strip().lower() == "true":
                continue
            try:
                flux = float(r["g_flux"])
                ferr = float(r["g_flux_error"])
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
        if len(pts) >= verify.MIN_EPOCHS:
            t0 = pts[0][0]
            pool.append((sid, [p[0] - t0 for p in pts], [p[1] for p in pts],
                         [p[2] for p in pts]) + (mode[sid],))
    return pool


def moments(m):
    n = len(m)
    mu = sum(m) / n
    sd = statistics.pstdev(m) or 1e-9
    z = [(x - mu) / sd for x in m]
    return (sum(v ** 3 for v in z) / n, sum(v ** 4 for v in z) / n, sd)


def main():
    pool = pool_with_ids()
    mix = int(hashlib.md5(verify.SERIES.read_bytes()).hexdigest()[:12], 16)
    ids = list(range(len(pool)))
    random.Random(verify.SEED_SPLIT ^ mix).shuffle(ids)
    half = len(ids) // 2
    test_idx = sorted(ids[half:])
    test = [(pool[i][0], pool[i][4]) for i in test_idx]   # (sid, (mode,P,Perr))
    y = [t[1][0] for t in test]

    train, curves, _ = verify.load_split()
    order, err = verify.run_artifact(
        os.path.abspath(str(ROOT / "results/night3/best/rank.py")), train, curves)
    if err:
        raise SystemExit("champion run failed: " + err)
    rank_of = {i: k for k, i in enumerate(order, 1)}

    n_rrc = sum(y)
    budget = n_rrc
    rows = []
    for i, sid, (mode_lbl, P, Perr) in [(i, *test[i]) for i in range(len(test))]:
        if rank_of[i] <= budget and mode_lbl == 0:
            rows.append(("model-says-RRc/DR2-RRab", i, sid, mode_lbl, P, Perr))
    missed = []
    for i, sid, (mode_lbl, P, Perr) in [(i, *test[i]) for i in range(len(test))]:
        if mode_lbl == 1 and rank_of[i] > budget:
            missed.append((i, sid, mode_lbl, P, Perr))

    with (OUT_DIR / "disagreements_review.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["case", "dr1_source_id", "champion_rank", "dr2_period_d",
                    "dr2_period_err", "n_epochs", "med_err_mag", "skew", "kurt",
                    "amp_mag", "period_regime", "moments_side", "tier"])
        counts = {}
        for _, i, sid, mode_lbl, P, Perr in sorted(rows, key=lambda r: rank_of[r[1]]):
            curve = curves[i]
            m = curve[1]
            sk, ku, amp = moments(m)
            med_err = statistics.median(curve[2])
            n_ep = len(m)
            # period regime (mode_lbl 0 = DR2 said RRab)
            regime = "ok"
            if mode_lbl == 0 and P < RRAB_LO:
                regime = "too_short_for_RRab"
            if mode_lbl == 0 and P > RRAB_HI:
                regime = "too_long_for_RRab"
            # moments side with model? RRc-like moments: skew > -0.30
            mom = "RRc-like" if sk > -0.30 else "RRab-like"
            good_data = n_ep >= 60 and med_err < 0.08
            if regime != "ok" and mom == "RRc-like" and Perr < 0.01:
                tier = "LABEL_SUSPECT"
            elif regime != "ok" or (mom == "RRc-like" and good_data and Perr < 0.005):
                tier = "LABEL_SUSPECT" if regime != "ok" else "AMBIGUOUS"
            elif regime == "ok" and mom == "RRab-like" and (not good_data or Perr < 0.002):
                tier = "LIKELY_MODEL"
            else:
                tier = "AMBIGUOUS"
            counts[tier] = counts.get(tier, 0) + 1
            w.writerow([sid, sid, rank_of[i], f"{P:.4f}", f"{Perr:.4f}", n_ep,
                        f"{med_err:.4f}", f"{sk:.3f}", f"{ku:.3f}", f"{amp:.3f}",
                        regime, mom, tier])
    with (OUT_DIR / "missed_rrc.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dr1_source_id", "champion_rank", "dr2_period_d",
                    "dr2_period_err", "n_epochs", "med_err_mag", "skew", "kurt"])
        for i, sid, mode_lbl, P, Perr in sorted(missed, key=lambda r: rank_of[r[0]]):
            m = curves[i][1]
            sk, ku, _ = moments(m)
            w.writerow([sid, rank_of[i], f"{P:.4f}", f"{Perr:.4f}", len(m),
                        f"{statistics.median(curves[i][2]):.4f}",
                        f"{sk:.3f}", f"{ku:.3f}"])
    print(f"RRc in test: {n_rrc}; prior budget {budget}")
    print(f"disagreements: {len(rows)}  tiers: {counts}")
    print(f"missed RRc (ranked below budget): {len(missed)}")


if __name__ == "__main__":
    main()
