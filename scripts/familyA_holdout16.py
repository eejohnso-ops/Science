#!/usr/bin/env python3
"""Night-16 closeout: champion pick + RESERVED family A paired re-grade.

sdssq-16 (the 8096/qwen4exp-node0 arm per correction 26) stopped at
wall (rc=1, 2026-12-21T16:33:39Z) with no closeout executed: its
watchdog expired without firing because its name predicate
matched the live sdssq-16w entries (substring collision).

Provenance, unchanged from capstone_holdout.py: grading code is
IMPORTED from goals/sdssq-16/checks/verify.py (the run's own pinned
verifier clone, md5 8720b85095614580f5f4cb628e89fa04); only the
module-level SEED_SPLIT is swapped and _split_cache reset. Series
bytes untouched; md5 loader guard stays armed.

Phase 1 (graded split 20261220): fresh re-grade of the FINAL
workspace files of the branches present in the last rounds;
champion = highest raw AP (ties -> earliest best ask in the
transcript). Phase 2 (family A, FIRST USE): champion AND
champ10/11 (md5 59db4251) paired per seed on 20270110-17.

Throughput discipline (user note): 2 workers, nice -n 19, started/
ended wall times recorded in the output header - the concurrent
16w run is grade-bound on the same host.
"""
import concurrent.futures
import hashlib
import importlib.util
import json
import pathlib
import re
import tempfile
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
VERIFY = ROOT / "goals/sdssq-16/checks/verify.py"
SEEDS_A = [20270110 + i for i in range(8)]
EMBED = ROOT / "results/night10/armW_champion.py"  # md5 59db4251...
EMBED_MD5 = "59db4251c71cc8e311be3881bf426a59"
OUT = ROOT / "results/night16/familyA-holdout.jsonl"


def load_verify(seed_split):
    src = VERIFY.read_text()
    assert f"SEED_SPLIT = 20261220" in src, "verifier drifted"
    src = src.replace("SEED_SPLIT = 20261220", f"SEED_SPLIT = {seed_split}")
    BASE = ROOT / "goals/_familyA_probe_tmp/checks"
    BASE.mkdir(parents=True, exist_ok=True)
    p = BASE / f"verify_{seed_split}.py"
    p.write_text(src)
    spec = importlib.util.spec_from_file_location(f"v{seed_split}", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def grade(vmod, path):
    with tempfile.TemporaryDirectory() as d:
        rp = pathlib.Path(d) / "rank.py"
        rp.write_text(pathlib.Path(path).read_text(encoding="utf-8"))
        train, test, y_test = vmod.load_split()
        order, err = vmod.run_artifact(rp, train, test)
        if err:
            return None, err
        return vmod.average_precision(order, y_test), None


def main():
    ts = {}
    ts["start_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    # champion candidates: branches alive in the final rounds
    rows = json.loads(
        (ROOT / "results/night16/transcript.jsonl").read_text().splitlines()[-1]
    )["iterations"]
    last_round = max(r["round"] for r in rows if r.get("round") is not None)
    finals = [r for r in rows if r["round"] == last_round and r.get("wrote")]
    cands = []
    for r in finals:
        p = pathlib.Path(r["wrote"])
        if not p.exists():
            print("MISSING", p)
            continue
        cands.append((p, r["i"]))
    print(f"final round {last_round}: {len(cands)} candidate files")

    v0 = load_verify(20261220)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        picks = list(ex.map(lambda c: (c, grade(v0, c[0])), cands))
    best = None
    for (path, ask_i), (ap, err) in picks:
        md5 = hashlib.md5(path.read_bytes()).hexdigest()
        print(f"graded-split {path.parent.name}: raw={ap if ap is None else round(ap,6)} md5={md5[:8]} err={err}")
        if ap is not None and (best is None or ap > best["raw"]
                               or (ap == best["raw"] and ask_i < best["ask_i"])):
            best = {"raw": ap, "md5": md5, "path": str(path), "ask_i": ask_i}
    assert best and hashlib.md5(EMBED.read_bytes()).hexdigest() == EMBED_MD5
    (ROOT / "results/night16/champion_meta.json").write_text(json.dumps(best, indent=1))
    print("champion:", best)

    champ = pathlib.Path(best["path"])
    with OUT.open("w") as out:
        hdr = dict(ts)
        hdr["family"] = "A (20270110-17, FIRST USE)"
        hdr["champion"] = best
        hdr["embed"] = {"md5": EMBED_MD5, "path": str(EMBED)}
        out.write(json.dumps(hdr) + "\n")
        for seed in SEEDS_A:
            v = load_verify(seed)
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
                fc = ex.submit(grade, v, champ)
                fe = ex.submit(grade, v, EMBED)
                ap_c, err_c = fc.result()
                ap_e, err_e = fe.result()
            row = {"seed": seed,
                   "champ16w8096": ap_c, "err_c": err_c,
                   "embed_59db4251": ap_e, "err_e": err_e,
                   "delta": (ap_c - ap_e) if (ap_c is not None and ap_e is not None) else None}
            out.write(json.dumps(row) + "\n")
            out.flush()
            print(row, flush=True)
    ts["end_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    print("window:", ts)


if __name__ == "__main__":
    main()
