#!/usr/bin/env python3
"""Label-stability study (step 2).

Inputs:
  data/gaia/mode_crossmatch.csv        (fetch_release_modes.py output)
  results/study/champion_fullpool_ranks.csv  (night-3 champion over all 2,488)
  data/gaia/series.csv                 (curve quality + moments)

Measures, over the DR2-labeled south-pole RR Lyrae pool:
  1. coverage of the RR Lyrae tables in DR3 and DR4 for pool stars;
  2. mode-label stability across release generations (flip matrices);
  3. flip rate vs photometric amplitude (tests the noise-attenuation story);
  4. the overnight champion as a fourth, independent opinion: for every
     boundary case (champion top-budget vs DR2 label) classify whether the
     next TWO survey generations side with the champion or with DR2;
  5. champion AP when graded against each generation's labels instead of
     DR2's (a cleaner reference generation should score HIGHER).

Outputs in results/study/:
  label_stability.csv      one row per pool star (modes, rank, quality)
  mode_corrections.csv     rows where >=1 later generation + champion side
                           against the DR2 label, none for it
  uncertain_modes.csv      splits / missing referee data on boundary cases
stdout: the summary tables for FINDINGS.md.
"""
import csv
import os
import statistics
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
XM = os.path.join(ROOT, "data", "gaia", "mode_crossmatch.csv")
RANKS = os.path.join(ROOT, "results", "study", "champion_fullpool_ranks.csv")
SERIES = os.path.join(ROOT, "data", "gaia", "series.csv")
OUT = os.path.join(ROOT, "results", "study")


def mode_of(pf, p1):
    pf, p1 = pf.strip(), p1.strip()
    if pf and p1:
        return "BOTH"
    if pf:
        return "RRab"
    if p1:
        return "RRc"
    return ""          # not in that release's RR Lyrae table


def curve_quality():
    q = {}
    with open(SERIES) as f:
        for r in csv.DictReader(f):
            if r["rejected_by_variability_processing"].strip().lower() == "true":
                continue
            sid = r["source_id"]
            try:
                flux = float(r["g_flux"]); ferr = float(r["g_flux_error"])
            except ValueError:
                continue
            if flux <= 0 or ferr <= 0:
                continue
            q.setdefault(sid, []).append((float(r["g_magnitude"]),
                                          1.0857 * ferr / flux))
    out = {}
    for sid, pts in q.items():
        m = [p[0] for p in pts]
        mu = sum(m) / len(m)
        sd = statistics.pstdev(m) or 0.0
        out[sid] = (len(m), statistics.median([p[1] for p in pts]), sd)
    return out


def main():
    rank_of = {}
    split_of = {}
    with open(RANKS) as f:
        for r in csv.DictReader(f):
            rank_of[r["dr1_source_id"]] = int(r["pool_rank"])
            split_of[r["dr1_source_id"]] = r["split"]
    qual = curve_quality()

    rows = []
    with open(XM) as f:
        for r in csv.DictReader(f):
            sid = r["dr1_source_id"]
            m2, m3, m4 = mode_of(r["dr2_pf"], r["dr2_p1_o"]), \
                mode_of(r["dr3_pf"], r["dr3_p1_o"]), \
                mode_of(r["dr4_pf"], r["dr4_p1_o"])
            if m2 in ("", "BOTH"):
                continue                      # pool definition (single-mode DR2)
            n_ep, med_err, amp = qual.get(sid, (0, 0.0, 0.0))
            rows.append({
                "dr1_source_id": sid, "dr2_mode": m2, "dr3_mode": m3,
                "dr4_mode": m4, "champion_rank": rank_of[sid],
                "split": split_of[sid], "n_epochs": n_ep,
                "med_err_mag": round(med_err, 4), "amp_mag": round(amp, 3),
            })
    n = len(rows)
    n_pool_rrc = sum(1 for r in rows if r["dr2_mode"] == "RRc")
    budget = n_pool_rrc
    for r in rows:
        r["champ_rrc"] = r["champion_rank"] <= budget
        r["agree_dr2_dr3"] = ("" if not r["dr3_mode"] or r["dr2_mode"] == r["dr3_mode"]
                              else "FLIP")
        r["agree_dr3_dr4"] = ("" if not r["dr3_mode"] or not r["dr4_mode"]
                              or r["dr3_mode"] == r["dr4_mode"] else "FLIP")
        r["agree_dr2_dr4"] = ("" if not r["dr4_mode"] or r["dr2_mode"] == r["dr4_mode"]
                              else "FLIP")

    # ---- 1. coverage -------------------------------------------------
    p3 = sum(1 for r in rows if r["dr3_mode"])
    p4 = sum(1 for r in rows if r["dr4_mode"])
    print(f"pool: {n} stars, DR2 RRc = {n_pool_rrc} "
          f"(prior budget {budget})")
    print(f"coverage: in DR3 RRlyr table {p3}/{n} ({p3/n:.1%}); "
          f"in DR4 {p4}/{n} ({p4/n:.1%})")

    # ---- 2. stability matrices ---------------------------------------
    def mat(a, b, la, lb):
        c = {}
        for r in rows:
            if r[a] and r[b]:
                c[(r[a], r[b])] = c.get((r[a], r[b]), 0) + 1
        tot = sum(c.values())
        flips = sum(v for k, v in c.items() if k[0] != k[1])
        print(f"\n{la} -> {lb} (both present: {tot}):")
        for k in sorted(c):
            tag = "  <-- MODE FLIP" if k[0] != k[1] else ""
            print(f"  {k[0]:>5} -> {k[1]:<5} {c[k]:>4}{tag}")
        print(f"  flip rate: {flips}/{tot} = {flips/tot:.1%}")
        return flips, tot
    mat("dr2_mode", "dr3_mode", "DR2", "DR3")
    mat("dr3_mode", "dr4_mode", "DR3", "DR4")
    mat("dr2_mode", "dr4_mode", "DR2", "DR4")

    # ---- 3. flip rate vs amplitude quintiles --------------------------
    amps = sorted(r["amp_mag"] for r in rows)
    qs = [amps[int(len(amps) * q / 5)] for q in range(5)]
    print("\namplitude quintile vs DR2->DR3 flip rate:")
    for q in range(5):
        lo, hi = qs[q], (qs[q + 1] if q < 4 else 1e9)
        sub = [r for r in rows if lo <= r["amp_mag"] < hi and r["dr3_mode"]]
        fl = sum(1 for r in sub if r["dr2_mode"] != r["dr3_mode"])
        if sub:
            print(f"  Q{q+1} amp [{lo:.3f},{hi:.3f}): {fl}/{len(sub)} = "
                  f"{fl/len(sub):.1%}")

    # ---- 4. champion as fourth opinion on boundary cases --------------
    def release_support(r, champ):
        """(+1 release sides with champion, -1 sides with DR2, 0 neutral).
        A BOTH (two-mode) solution contradicts the clean single-mode DR2
        label and contains the champion's claimed mode: it sides with the
        champion that the DR2 label is not the whole story."""
        sc = 0
        want = "RRc" if champ else "RRab"
        for rel in ("dr3_mode", "dr4_mode"):
            m = r[rel]
            if not m:
                continue
            if m == want or m == "BOTH":
                sc += 1
            elif m == r["dr2_mode"]:
                sc -= 1
        return sc

    disagree = [r for r in rows if r["champ_rrc"] and r["dr2_mode"] == "RRab"]
    missed = [r for r in rows if not r["champ_rrc"] and r["dr2_mode"] == "RRc"]
    print(f"\nfull-pool boundary cases: {len(disagree)} champion-RRc vs "
          f"DR2-RRab; {len(missed)} DR2-RRc missed by champion budget")

    corr, unc = [], []
    for r in disagree + missed:
        champ = r["champ_rrc"]
        sc = release_support(r, champ)
        present = sum(1 for k in ("dr3_mode", "dr4_mode") if r[k])
        if sc >= 1:
            verdict = ("VINDICATED_2GEN" if sc >= 2 else
                       "VINDICATED_1GEN")
        elif sc == -1:
            verdict = "DR2_HELD"
        elif sc == 0 and present == 2:
            verdict = "REFEREE_SPLIT"
        else:
            verdict = "NO_REFEREE"
        r["verdict"] = verdict
        (corr if sc >= 1 else unc).append(r)
    print("boundary verdicts:",
          {v: sum(1 for r in disagree + missed if r["verdict"] == v)
           for v in ("VINDICATED_2GEN", "VINDICATED_1GEN", "REFEREE_SPLIT",
                     "DR2_HELD", "NO_REFEREE")})

    # stability context for the boundary cases themselves
    b_flip = sum(1 for r in disagree + missed if r["agree_dr2_dr3"])
    m3 = sum(1 for r in disagree + missed if r["dr3_mode"])
    print(f"boundary cases with DR3 present: {m3}; of those DR2->DR3 flips: "
          f"{b_flip}  (pool-wide: "
          f"{sum(1 for r in rows if r['agree_dr2_dr3'])}/{p3})")

    # ---- 5. champion AP vs each generation's labels -------------------
    sys.path.insert(0, os.path.join(ROOT, "goals", "rrlyrae-modes", "checks"))
    import verify  # noqa: E402
    def ap_vs(label_key, sub):
        lab = [1 if r[label_key] == "RRc" else 0 for r in sub]
        order = sorted(range(len(sub)), key=lambda i: sub[i]["champion_rank"])
        return verify.average_precision(order, lab), sum(lab), len(sub)
    for key, la in (("dr2_mode", "DR2"), ("dr3_mode", "DR3"),
                    ("dr4_mode", "DR4")):
        sub = [r for r in rows if r[key] and r[key] != "BOTH"]
        a, nr, nt = ap_vs(key, sub)
        print(f"champion AP graded on {la} labels: {a:.4f} "
              f"(test-like subset n={nt}, RRc prevalence {nr/nt:.3f})")
        subT = [r for r in sub if r["split"] == "test"]
        aT, nrT, ntT = ap_vs(key, subT)
        print(f"   held-out-split only: {aT:.4f} (n={ntT})")

    # ---- outputs -------------------------------------------------------
    os.makedirs(OUT, exist_ok=True)
    cols = ["dr1_source_id", "dr2_mode", "dr3_mode", "dr4_mode",
            "champion_rank", "champ_rrc", "split", "n_epochs", "med_err_mag",
            "amp_mag", "agree_dr2_dr3", "agree_dr3_dr4", "agree_dr2_dr4"]
    with open(os.path.join(OUT, "label_stability.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols + ["verdict"], extrasaction="ignore")
        w.writeheader()
        for r in sorted(rows, key=lambda r: r["champion_rank"]):
            w.writerow(r)
    bcols = cols + ["verdict"]
    with open(os.path.join(OUT, "mode_corrections.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=bcols, extrasaction="ignore")
        w.writeheader()
        for r in sorted(corr, key=lambda r: r["champion_rank"]):
            w.writerow(r)
    with open(os.path.join(OUT, "uncertain_modes.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=bcols, extrasaction="ignore")
        w.writeheader()
        for r in sorted(unc, key=lambda r: r["champion_rank"]):
            w.writerow(r)
    print(f"\nwrote label_stability.csv ({n}), mode_corrections.csv ({len(corr)}), "
          f"uncertain_modes.csv ({len(unc)})")


if __name__ == "__main__":
    main()
