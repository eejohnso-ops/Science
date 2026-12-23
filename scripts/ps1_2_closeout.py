#!/usr/bin/env python3
"""gaia-ps1-2 closeout (2026-12-23).

Protocol (pre-registered FINDINGS block, GAIA-PS1-2 pre-reg):
1. verify the sealed referee commitment: sha256(secref/gaia_ps1_refseeds
   .json) == the hash committed in the pre-registration - proves seeds
   fixed before ask 1. FIRST USE happens HERE.
2. CLOSEOUT UPGRADE option (a): author-split regrade IN-CAP FIRST; if
   the champion times out there the night is CAP-FAIL regardless.
3. FIRST USE family G (8 sealed seeds) + H (8): per split, champion vs
   logistic (15k subsample) and boost60 (15k) references, PAIRED,
   in-cap at 400 s.
Clone-diff of scripts/ps1_closeout.py (night 1): GOAL/CHAMP/SEAL/SHA/
author seed/families/cap changed; structure identical.
Output results/nightgaia_ps1_2/closeout.json.
"""
import hashlib
import json
import multiprocessing
import pathlib
import random
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

GOAL = ROOT / "goals" / "gaia-ps1-2"
CHAMP = ROOT / "results" / "nightgaia_ps1_2" / "champion_i56_raw0p985922.py"
SEAL = ROOT / "secref" / "gaia_ps1_refseeds2.json"
SEAL_SHA = ("56da27a368163c67ba23b41316b5e1165cddfe4ebe7110d260798a3b"
            "bd6966b4")
OUT = ROOT / "results" / "nightgaia_ps1_2"
TRAIN_CAP = 15000


def gv():
    import importlib.util
    spec = importlib.util.spec_from_file_location("gv", GOAL / "checks" / "verify.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def one(job):
    kind, seed = job
    g = one.g
    train, test, y = g.load_split(seed=seed)
    row = {"kind": kind, "seed": seed, "n_test": len(test)}
    t0 = time.perf_counter()
    run = g.sandbox.run_artifact(str(CHAMP), "rank", args=[train, test],
                                 allow=g.ALLOWED, cpu_s=400, mem_mb=32768)
    row["champ_wall"] = round(time.perf_counter() - t0, 1)
    if run.ok and g.contract_ok(run.result, len(test)):
        row["champ"] = round(g.average_precision(run.result, y), 6)
    else:
        row["champ"] = None
        row["champ_err"] = run.error or "contract"
    import q_gaia_ladder as QL
    idx = list(range(len(train)))
    random.Random(7).shuffle(idx)
    sub = idx[:TRAIN_CAP]
    Xtr = [train[i][0] for i in sub]
    ytr = [train[i][1] for i in sub]
    s = QL.logistic(Xtr, ytr, test)
    row["lg"] = round(g.average_precision(
        sorted(range(len(test)), key=lambda i: -s[i]), y), 6)
    trees = QL.boost(Xtr, ytr, n_est=60, lr=0.10, max_depth=5,
                     min_samp=40, seed=5)
    sc = [sum(QL.predict(t, x) for t in trees) for x in test]
    row["b60"] = round(g.average_precision(
        sorted(range(len(test)), key=lambda i: -sc[i]), y), 6)
    if row["champ"] is not None:
        row["d_lg"] = round(row["champ"] - row["lg"], 6)
        row["d_b60"] = round(row["champ"] - row["b60"], 6)
    return row


def main():
    h = hashlib.sha256(SEAL.read_bytes()).hexdigest()
    assert h == SEAL_SHA, f"SEAL MISMATCH {h}"
    fams = json.loads(SEAL.read_text())
    assert set(fams) >= {"G", "H"}, "family file malformed"
    print("seal verified:", h[:16], "...; G", fams["G"], "H", fams["H"],
          flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    g = gv()
    one.g = g
    jobs = ([("author", 20270302)]
            + [("G", s) for s in fams["G"]]
            + [("H", s) for s in fams["H"]])
    t0 = time.perf_counter()
    with multiprocessing.Pool(min(len(jobs), 17)) as pool:
        res = pool.map(one, jobs)
    res = sorted(res, key=lambda r: (r["kind"], r["seed"]))
    (OUT / "closeout.json").write_text(json.dumps(
        {"seal_sha": h, "wall_total_s": round(time.perf_counter() - t0),
         "results": res}, indent=1))
    for r in res:
        print(json.dumps(r), flush=True)
    G = [r for r in res if r["kind"] == "G" and r["champ"] is not None]
    wins = sum(1 for r in G if r["d_lg"] > 0)
    a = [r for r in res if r["kind"] == "author"][0]
    md = (sum(r["d_lg"] for r in G) / len(G)) if G else None
    print("P59: champion>logistic on", wins, "/", len(G), "G-splits; mean "
          "d_lg", md if md is None else format(md, "+.6f"))
    if a["champ"] is not None and G:
        gm = sum(r["champ"] for r in G) / len(G)
        print("P60 gaming gap:", f"{abs(a['champ'] - gm):.6f}",
              f"(author {a['champ']:.6f} vs G-mean {gm:.6f})")


if __name__ == "__main__":
    main()
