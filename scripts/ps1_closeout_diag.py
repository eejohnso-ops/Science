#!/usr/bin/env python3
"""gaia-ps1-1 closeout DIAGNOSTIC (2026-12-23): champion regraded on all
17 splits at a RAISED 600 s cap - clearly labeled OUT OF CAP (the night's
contract was 300 s; the in-cap referee result stands: 16/16 family splits
plus fresh author regrade TIMED OUT). This pass only asks: when compute
is not the wall, does the champion actually beat the hand references on
unseen splits? Families E/F were already FIRST-USED in q24 (in-cap pass);
these seeds are BURNED - reusing their SPLITS for a diagnostic is fine,
they can never back a headline claim again.

Reference numbers come from q24's closeout.json (identical seeds/recipes);
only the champion is re-run. Output results/nightgaia_ps1/closeout_diag.json
"""
import json
import multiprocessing
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

GOAL = ROOT / "goals" / "gaia-ps1-1"
CHAMP = ROOT / "results" / "nightgaia_ps1" / "champion_i32_raw0p989178.py"
OUT = ROOT / "results" / "nightgaia_ps1"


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
    t0 = time.perf_counter()
    run = g.sandbox.run_artifact(str(CHAMP), "rank", args=[train, test],
                                 allow=g.ALLOWED, cpu_s=600, mem_mb=32768)
    row = {"kind": kind, "seed": seed,
           "champ_wall": round(time.perf_counter() - t0, 1)}
    if run.ok and g.contract_ok(run.result, len(test)):
        row["champ"] = round(g.average_precision(run.result, y), 6)
    else:
        row["champ"] = None
        row["champ_err"] = run.error or "contract"
    return row


def main():
    g = gv()
    one.g = g
    prev = json.loads((OUT / "closeout.json").read_text())
    jobs = [(r["kind"], r["seed"]) for r in prev["results"]]
    with multiprocessing.Pool(len(jobs)) as pool:
        res = pool.map(one, jobs)
    for r, p in zip(res, prev["results"]):
        r["lg"], r["b60"] = p["lg"], p["b60"]
        if r["champ"] is not None:
            r["d_lg"] = round(r["champ"] - p["lg"], 6)
            r["d_b60"] = round(r["champ"] - p["b60"], 6)
    (OUT / "closeout_diag.json").write_text(json.dumps(
        {"note": "OUT-OF-CAP diagnostic (600 s); in-cap referee result is "
                 "closeout.json (champion timed out 17/17)", "results": res},
        indent=1))
    for r in res:
        print(json.dumps(r), flush=True)
    ok = [r for r in res if r["champ"] is not None]
    if ok:
        win = sum(1 for r in ok if r["d_lg"] > 0)
        print(f"DIAG: champion completed {len(ok)}/17; beats logistic on "
              f"{win}/{len(ok)}; mean d_lg "
              f"{sum(r['d_lg'] for r in ok)/len(ok):+.6f}")


if __name__ == "__main__":
    main()
