#!/usr/bin/env python3
"""Program-2 capstone: fresh-holdout re-grade of the champions
(correction-14 selection-in-sample debt).

WHAT IT MEASURES. Every ladder number so far was read off the ONE
graded split (SEED_SPLIT 20261220): dozens of design decisions by
author probes and model loops were SELECTED against that test half.
This re-grades the pinned champion artifacts on FRESH 50/50 splits
(new seeds, same md5-mixing scheme, same pinned series bytes - the
md5 guard stays armed). Each artifact fits in-process on the fresh
train half under the unchanged in-memory contract (sandbox identical
to goal 11: cpu_s 240, mem 32 GiB) and is scored on the fresh test
half by the pinned average_precision.

DISCLOSED LIMITS (pre-registered, see the capstone block in
results/FINDINGS.md): object-level overlap remains - all 16,120
objects were available as fit-time train in every grading, so this
tests SPLIT-LEVEL selection stability, not population generalization
to new survey rows. Three seeds give a spread, not a confidence
interval. No new data is fetched (SkyServer flakiness stays out of
the capstone).

Grading code provenance: imported from goals/sdssq-11/checks/verify.py
(byte-pinned ruler); only the module-level SEED_SPLIT variable is
swapped and _split_cache reset. Nothing else is re-implemented.
"""
import argparse
import concurrent.futures
import hashlib
import importlib.util
import json
import pathlib
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
VERIFY = ROOT / "goals/sdssq-11/checks/verify.py"

ARTIFACTS = [  # (label, path, expected md5, raw on graded split 20261220)
    ("champ9",  ROOT / "results/night9/champion_rank.py",
     "673c61426f58cecbf0f708d85dea3b36", 0.980710),
    ("champ10", ROOT / "results/night10/armW_champion.py",
     "59db4251c71cc8e311be3881bf426a59", 0.989952),
    ("champ11", ROOT / "results/night11/best/rank.py",
     "f1513484e9706ac585940e28c0e2ee80", 0.989952),
    ("armX10",  ROOT / "results/night10/armX_champion.py",
     "b0ca920c8b08236299bdc277e2a34736", 0.986420),
    ("reference", ROOT / "reference/reference_sdssq.py", None, 0.800006),
]
SEEDS = [20261221, 20261222, 20261223]


def grade(vmod, path):
    """One artifact on the CURRENTLY-set vmod.SEED_SPLIT split."""
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        p = pathlib.Path(d) / "rank.py"
        p.write_text(path.read_text(encoding="utf-8"))
        train, test, y_test = vmod.load_split()
        order, err = vmod.run_artifact(p, train, test)
        if err:
            return None, err
        if not vmod.contract_ok(order, len(test)):
            return None, "contract violation"
        return vmod.average_precision(order, y_test), None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "results/capstone-holdout.jsonl"))
    a = ap.parse_args()

    spec = importlib.util.spec_from_file_location("v", VERIFY)
    v = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(v)

    for label, path, want_md5, _ in ARTIFACTS:
        actual = hashlib.md5(path.read_bytes()).hexdigest()
        if want_md5 and actual != want_md5:
            raise SystemExit(f"md5 guard: {label} {actual} != {want_md5}")
        print(f"md5 ok: {label} {actual}")

    rows = []
    for seed in SEEDS:
        v.SEED_SPLIT = seed
        v._split_cache = None
        with concurrent.futures.ThreadPoolExecutor(max_workers=5) as ex:
            futs = {label: ex.submit(grade, v, path)
                    for label, path, _, _ in ARTIFACTS}
            for label, fut in futs.items():
                apv, err = fut.result()
                graded = next(g for l, _, _, g in ARTIFACTS if l == label)
                row = {"seed": seed, "artifact": label,
                       "ap": apv, "err": err, "graded_ap": graded,
                       "delta": (round(apv - graded, 6) if apv else None)}
                rows.append(row)
                print(json.dumps(row), flush=True)
    with open(a.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
