#!/usr/bin/env python3
"""gaia-ps1-1 closeout (2026-12-23).

Protocol (mirrors gaia_closeout.py):
1. verify the sealed referee commitment: sha256(secref/gaia_ps1_refseeds
   .json) == the hash committed in the FINDINGS pre-registration block -
   proves seeds fixed before ask 1. FIRST USE happens HERE, in this
   script, before any family number exists anywhere.
2. author split (20270301): regrade champion through the sandbox,
   measure child CPU vs the 300 s cap.
3. FIRST USE family E (8 sealed seeds): per split, champion vs the two
   cap-fitting hand references (logistic 15k; boost60 15k) - PAIRED on
   the same split.
4. family F (8 seeds): replicate champion vs references (burned on use).
5. references also graded on the author split (same-split statements).
17 jobs in a process Pool. Output results/nightgaia_ps1/closeout.json.
"""
import hashlib
import json
import multiprocessing
import pathlib
import random
import resource
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

GOAL = ROOT / "goals" / "gaia-ps1-1"
CHAMP = ROOT / "results" / "nightgaia_ps1" / "champion_i32_raw0p989178.py"
SEAL = ROOT / "secref" / "gaia_ps1_refseeds.json"
SEAL_SHA = ("bbbc8d246e38da046df11ae4fcf586b7b5e7970f08925aa1f98e1d2d"
            "a33eff1e")
OUT = ROOT / "results" / "nightgaia_ps1"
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
    # champion through the real sandbox (honest: may time out at cap)
    t0 = time.perf_counter()
    run = g.sandbox.run_artifact(str(CHAMP), "rank", args=[train, test],
                                 allow=g.ALLOWED, cpu_s=300, mem_mb=32768)
    row["champ_wall"] = round(time.perf_counter() - t0, 1)
    if run.ok and g.contract_ok(run.result, len(test)):
        row["champ"] = round(g.average_precision(run.result, y), 6)
    else:
        row["champ"] = None
        row["champ_err"] = run.error or "contract"
    # hand references: logistic (barcal recipe, subsample seed 7)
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
    # 1) seal
    h = hashlib.sha256(SEAL.read_bytes()).hexdigest()
    assert h == SEAL_SHA, f"SEAL MISMATCH {h}"
    fams = json.loads(SEAL.read_text())
    assert set(fams) >= {"E", "F"}, "family file malformed"
    print("seal verified:", h[:16], "...; E", fams["E"], "F", fams["F"],
          flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    g = gv()
    one.g = g
    jobs = ([("author", 20270301)]
            + [("E", s) for s in fams["E"]]
            + [("F", s) for s in fams["F"]])
    t0 = time.perf_counter()
    with multiprocessing.Pool(min(len(jobs), 17)) as pool:
        res = pool.map(one, jobs)
    res = sorted(res, key=lambda r: (r["kind"], r["seed"]))
    (OUT / "closeout.json").write_text(json.dumps(
        {"seal_sha": h, "wall_total_s": round(time.perf_counter() - t0),
         "results": res}, indent=1))
    for r in res:
        print(json.dumps(r), flush=True)
    # P52/P55 summary
    # (2026-12-12 fix: this print crashed with NoneType format when every
    # family split timed out; closeout.json itself was already written.)
    E = [r for r in res if r["kind"] == "E" and r["champ"] is not None]
    wins = sum(1 for r in E if r["d_lg"] > 0)
    mean_d = sum(r["d_lg"] for r in E) / len(E) if E else None
    a = [r for r in res if r["kind"] == "author"][0]
    print("P52: champion>logistic on", wins, "/", len(E), "E-splits; "
          f"mean d_lg {mean_d if mean_d is None else format(mean_d, '+.6f')}")
    if a["champ"] is not None and E:
        e_mean = sum(r["champ"] for r in E) / len(E)
        print("P55 gaming gap:", f"{abs(a['champ'] - e_mean):.6f}",
              "(author champ", f"{a['champ']:.6f}", "vs E-family mean champ",
              f"{e_mean:.6f})")


if __name__ == "__main__":
    main()
