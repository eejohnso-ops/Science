#!/usr/bin/env python3
"""gaia-lpv-1 closeout (2026-12-22).

Sequence (protocol):
1. verify the sealed referee commitment: sha256(secref/gaia_refseeds.json)
   must equal the hash committed in FINDINGS pre-registration (14697ee) -
   proves the seeds were fixed before ask 1.
2. author split (seed 20270129): regrade champion through the sandbox,
   measure child CPU (RUSAGE_CHILDREN delta) vs the 240 s cap (P44 flag rule).
3. FIRST USE family C (8 sealed seeds): per seed, pair champion vs the
   ladder recipe A (same 60-tree boost the hand ladder ran, incl. the 2
   color terms, same subsample seed) -> P47 verdicts.
4. family D (8 seeds): replicate champion vs A (extra confirmation, burned
   on use).
5. ladder A also fit on the AUTHOR split for a same-split P46 statement.
All 17 split-jobs run in a process Pool (families independent; GIL ->
processes; user policy ~50% cores). Output: results/nightgaia1/closeout.json
"""
import hashlib
import json
import multiprocessing
import pathlib
import random
import re
import resource
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
GOAL = ROOT / "goals" / "gaia-lpv-1"
OUT = ROOT / "results" / "nightgaia1"

import importlib.util
spec = importlib.util.spec_from_file_location("gv", GOAL / "checks" / "verify.py")
gv = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gv)

import q_gaia_ladder as QL  # proven boost/average_precision (v2 fixed)

SEALED = ROOT / "secref" / "gaia_refseeds.json"
COMMITTED_SHA256 = "bd3755736bb26feabeed7796de4895b777a944cb09811839f28cd94872571934"
CHAMP = GOAL / "best" / "rank.py"

# ladder feature order: verifier pool feats (54) + 2 colors, as ladder ran
FNAMES = gv.feature_names()
IG, IB, IR = FNAMES.index("mean_mag_g_fov"), FNAMES.index("mean_mag_bp"), FNAMES.index("mean_mag_rp")


def xfeat(feats):
    return feats + [feats[IG] - feats[IB], feats[IB] - feats[IR]]


def ladder_A(Xtr, ytr, Xte, yte):
    idx = list(range(len(Xtr)))
    random.Random(3).shuffle(idx)
    sub = idx[:QL.MAX_TRAIN]
    trees = QL.boost([Xtr[i] for i in sub], [ytr[i] for i in sub],
                     n_est=60, lr=0.10, max_depth=5, min_samp=40, seed=5)
    s = [sum(QL.predict(t, x) for t in trees) for x in Xte]
    return QL.average_precision(sorted(range(len(Xte)), key=lambda i: -s[i]), yte)


def grade_champion(train, test):
    t0 = time.perf_counter()
    ru0 = resource.getrusage(resource.RUSAGE_CHILDREN)
    order, err = gv.run_artifact(CHAMP.resolve(), train, test)
    ru = resource.getrusage(resource.RUSAGE_CHILDREN)
    dt = time.perf_counter() - t0
    cpu = (ru.ru_utime - ru0.ru_utime) + (ru.ru_stime - ru0.ru_stime)
    assert err is None, err
    assert gv.contract_ok(order, len(test))
    return order, dt, cpu


def job(spec):
    """one referee/holdout split: champion pair + ladder A pair."""
    label, seed = spec
    train, test, y = gv.load_split(seed=seed)
    order, wall, cpu = grade_champion(train, test)
    ap_champ = gv.average_precision(order, y)
    ap_a = ladder_A([xfeat(t[0]) for t in train], [t[1] for t in train],
                    [xfeat(f) for f in test], y)
    return {"family": label, "seed": seed, "n_test": len(test),
            "prev": sum(y) / len(test), "ap_champ": ap_champ,
            "ap_ladderA": ap_a, "delta": ap_champ - ap_a,
            "champ_wall_s": round(wall, 1), "champ_cpu_s": round(cpu, 1)}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    blob = SEALED.read_bytes()
    sha = hashlib.sha256(blob).hexdigest()
    assert sha == COMMITTED_SHA256, f"sealed file hash {sha} != committed {COMMITTED_SHA256}"
    seeds = json.loads(blob)
    print("seal verified: sha256 matches pre-registration commitment", flush=True)

    # author split: champion regrade (fresh, authoritative)
    train, test, y = gv.load_split()
    order, wall, cpu = grade_champion(train, test)
    ap_auth = gv.average_precision(order, y)
    print(f"author split: champ AP {ap_auth:.6f}  wall {wall:.1f}s  cpu {cpu:.1f}s "
          f"({cpu/240:.1%} of cap)", flush=True)

    # ladder A on author split runs IN THE POOL with the referee splits
    specs = [("AUTH", gv.SEED_SPLIT)] + [("C", s) for s in seeds["familyC"]] + \
            [("D", s) for s in seeds["familyD"]]
    t0 = time.perf_counter()
    res = []
    with multiprocessing.Pool(9) as pool:
        for r in pool.imap_unordered(job, specs):
            res.append(r)
            print(f"  [{len(res)}/17 {time.perf_counter()-t0:.0f}s] {r['family']} {r['seed']}: "
                  f"champ {r['ap_champ']:.4f} vs A {r['ap_ladderA']:.4f} delta {r['delta']:+.4f} "
                  f"cpu {r['champ_cpu_s']}s", flush=True)
    ap_a_auth = next(r["ap_ladderA"] for r in res if r["family"] == "AUTH")
    print(f"author split: ladder A AP {ap_a_auth:.6f} (same-split P46 basis)", flush=True)

    summary = {
        "author_split": {"seed": gv.SEED_SPLIT, "ap_champ": ap_auth,
                         "ap_ladderA_same_split": ap_a_auth,
                         "champ_cpu_s": round(cpu, 1), "cap_s": 240,
                         "cpu_frac": round(cpu / 240, 3)},
        "referee": res,
        "familyC_wins": sum(1 for r in res if r["family"] == "C" and r["delta"] > 0),
        "familyC_mean_delta": sum(r["delta"] for r in res if r["family"] == "C") / 8,
        "familyD_wins": sum(1 for r in res if r["family"] == "D" and r["delta"] > 0),
        "familyD_mean_delta": sum(r["delta"] for r in res if r["family"] == "D") / 8,
        "familyC_mean_ap": sum(r["ap_champ"] for r in res if r["family"] == "C") / 8,
    }
    (OUT / "closeout.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: v for k, v in summary.items() if k != "referee"}, indent=1))


if __name__ == "__main__":
    main()
