#!/usr/bin/env python3
"""gaia-ps1-3 closeout (2026-12-23).

Protocol (pre-registered FINDINGS block, GAIA-PS1-3 pre-reg):
1. verify the sealed referee commitment: sha256(secref/gaia_ps1_refseeds
   .json) == the hash committed in the pre-registration - proves seeds
   fixed before ask 1. FIRST USE happens HERE.
2. CLOSEOUT UPGRADE option (a): author-split regrade IN-CAP FIRST; if
   the champion times out there the night is CAP-FAIL regardless.
3. FIRST USE family I (8 sealed seeds) + J (8): per split, champion vs
   logistic (15k subsample) and boost60 (15k) references, PAIRED,
   in-cap at 400 s.
Clone-diff of scripts/ps1_2_closeout.py (night 2): GOAL/CHAMP/SEAL/SHA/
author seed/families/cap changed; structure identical.
Output results/nightgaia_ps1_3/closeout.json.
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

GOAL = ROOT / "goals" / "gaia-ps1-3"
CHAMP = ROOT / "results" / "nightgaia_ps1_3" / "champion_i3_raw0p983875.py"
SEAL = ROOT / "secref" / "gaia_ps1_refseeds3.json"
SEAL_SHA = ("bc6311d54c99e50c5f9e06e81c075580117e1c5427f4c9ffe22f7aa7"
            "b0d59166")
OUT = ROOT / "results" / "nightgaia_ps1_3"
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
    assert set(fams) >= {"I", "J"}, "family file malformed"
    print("seal verified:", h[:16], "...; I", fams["I"], "J", fams["J"],
          flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    g = gv()
    one.g = g
    jobs = ([("author", 20270303)]
            + [("I", s) for s in fams["I"]]
            + [("J", s) for s in fams["J"]])
    t0 = time.perf_counter()
    with multiprocessing.Pool(min(len(jobs), 17)) as pool:
        res = pool.map(one, jobs)
    res = sorted(res, key=lambda r: (r["kind"], r["seed"]))
    (OUT / "closeout.json").write_text(json.dumps(
        {"seal_sha": h, "wall_total_s": round(time.perf_counter() - t0),
         "results": res}, indent=1))
    for r in res:
        print(json.dumps(r), flush=True)
    I = [r for r in res if r["kind"] == "I" and r["champ"] is not None]
    wins = sum(1 for r in I if r["d_lg"] > 0)
    a = [r for r in res if r["kind"] == "author"][0]
    md = (sum(r["d_lg"] for r in I) / len(I)) if I else None
    print("P66: champion>logistic on", wins, "/", len(I), "I-splits; mean "
          "d_lg", md if md is None else format(md, "+.6f"))
    if a["champ"] is not None and I:
        gm = sum(r["champ"] for r in I) / len(I)
        print("P67 gaming gap:", f"{abs(a['champ'] - gm):.6f}",
              f"(author {a['champ']:.6f} vs I-mean {gm:.6f})")


if __name__ == "__main__":
    main()
