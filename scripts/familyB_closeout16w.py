#!/usr/bin/env python3
"""Night-16w closeout: champion pick + RESERVED family B first use + arm rule.

sdssq-16w (the 3090/qwen4-35b-a3b COLD ARM) stopped at wall (rc=1,
2026-12-22T04:22:08Z, 43606 s > 43200 s budget), 537 scored asks.

Provenance unchanged from capstone_holdout.py / familyA_holdout16.py:
grading imported from goals/sdssq-16w/checks/verify.py (the run's own pinned
clone, md5 8720b850956145809561... verified by assert below); only module-level
SEED_SPLIT is swapped; series bytes untouched; md5 loader guard armed.

Phase 0 (graded split 20261220): fresh re-grade of final-round workspace
files; champion = highest raw AP, ties -> earliest best ask (normalized).
Phase 1 (family B 20270120-27, FIRST USE - nothing was ever graded on B
before this script): PAIRED per seed: 16w champion AND 8096-arm champion
(md5 8290667b, results/night16/champion_b49_0p9916.py) AND seed embed
(59db4251).
Phase 2: the 16w champion is ALSO paired on family A (20270110-17) - that
pool is BURNED (used at the 16 closeout), so these pairs are post-hoc and
labeled as such; they exist only so the pre-registered P41(b) arm rule can be
evaluated per family on the same two champions. The 8096-arm/embed family-A
numbers are read from results/night16/familyA-holdout.jsonl (not re-graded).

P41(b) rule (verbatim): arm X better than arm Y ONLY IF X leads >= 12/16
seeds AND mean paired delta > 0.0005 on EACH family; else "no detectable
arm difference".

Throughput discipline: 16w has EXITED, host otherwise free; 4 workers,
nice -n 19 (q7 ladder still running), window recorded in the header.
"""
import concurrent.futures
import hashlib
import importlib.util
import json
import pathlib
import tempfile
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
VERIFY = ROOT / "goals/sdssq-16w/checks/verify.py"
VERIFY_MD5 = "8720b85095614580f5f4cb628e89fa04"
SEEDS_B = [20270120 + i for i in range(8)]
SEEDS_A = [20270110 + i for i in range(8)]
ARM16 = ROOT / "results/night16/champion_b49_0p9916.py"
ARM16_MD5 = "8290667b4ba59b06bcbee5364e13f828"
EMBED = ROOT / "results/night10/armW_champion.py"
EMBED_MD5 = "59db4251c71cc8e311be3881bf426a59"
OUT = ROOT / "results/night16w/familyB-holdout.jsonl"
WORKERS = 4


def load_verify(seed_split):
    src = VERIFY.read_text()
    assert hashlib.md5(VERIFY.read_bytes()).hexdigest() == VERIFY_MD5, "verifier drifted"
    assert "SEED_SPLIT = 20261220" in src, "verifier drifted"
    src = src.replace("SEED_SPLIT = 20261220", f"SEED_SPLIT = {seed_split}")
    BASE = ROOT / "goals/_familyB_probe_tmp/checks"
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
    ts = {"start_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    assert hashlib.md5(ARM16.read_bytes()).hexdigest() == ARM16_MD5, "arm16 champ drifted"
    assert hashlib.md5(EMBED.read_bytes()).hexdigest() == EMBED_MD5, "embed drifted"

    rows = json.loads(
        (ROOT / "results/night16w/transcript.jsonl").read_text().splitlines()[-1]
    )["iterations"]
    last_round = max(r["round"] for r in rows if r.get("round") is not None)
    finals = [r for r in rows if r["round"] == last_round and r.get("wrote")]
    cands = [(pathlib.Path(r["wrote"]), r["i"]) for r in finals
             if pathlib.Path(r["wrote"]).exists()]
    print(f"final round {last_round}: {len(cands)} candidate files", flush=True)

    # ---- phase 0: champion pick on the graded split
    v0 = load_verify(20261220)
    with concurrent.futures.ThreadPoolExecutor(max_workers=WORKERS) as ex:
        picks = list(ex.map(lambda c: (c, grade(v0, c[0])), cands))
    best = None
    for (path, ask_i), (ap, err) in picks:
        md5 = hashlib.md5(path.read_bytes()).hexdigest()
        print(f"graded-split {path.parent.name}: raw={ap if ap is None else round(ap,6)} "
              f"md5={md5[:8]} err={err}", flush=True)
        if ap is not None and (best is None or ap > best["raw"]
                               or (ap == best["raw"] and ask_i < best["ask_i"])):
            best = {"raw": ap, "md5": md5, "path": str(path), "ask_i": ask_i}
    assert best, "no candidate re-graded"
    (ROOT / "results/night16w/champion_meta.json").write_text(json.dumps(best, indent=1))
    print("champion:", best, flush=True)
    champ = pathlib.Path(best["path"])

    # ---- phase 1: family B first use, three-way paired
    with OUT.open("w") as out:
        hdr = dict(ts)
        hdr.update(family="B (20270120-27, FIRST USE)",
                   champion_16w=best,
                   arm16_8096={"md5": ARM16_MD5, "path": str(ARM16)},
                   embed={"md5": EMBED_MD5, "path": str(EMBED)},
                   workers=WORKERS, nice=19)
        out.write(json.dumps(hdr) + "\n")
        B = []
        for seed in SEEDS_B:
            v = load_verify(seed)
            with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
                fw = ex.submit(grade, v, champ)
                fx = ex.submit(grade, v, ARM16)
                fe = ex.submit(grade, v, EMBED)
                w, ew = fw.result(); x, exx = fx.result(); e, ee = fe.result()
            row = {"seed": seed, "champ16w": w, "err_w": ew,
                   "champ8096": x, "err_x": exx, "embed": e, "err_e": ee}
            B.append(row)
            out.write(json.dumps(row) + "\n"); out.flush()
            print("B", row, flush=True)

        # ---- phase 2: 16w champ on burned family A (post-hoc, labeled)
        A16w = {}
        for seed in SEEDS_A:
            v = load_verify(seed)
            w, err = grade(v, champ)
            A16w[seed] = (w, err)
            out.write(json.dumps({"seed": seed, "family": "A (BURNED, post-hoc)",
                                  "champ16w": w, "err_w": err}) + "\n")
            out.flush()
            print("A(post-hoc)", seed, w, err, flush=True)

    # ---- arm rule, exactly as pre-registered
    a_prior = [json.loads(l) for l in
               (ROOT / "results/night16/familyA-holdout.jsonl").read_text().splitlines()
               if l.startswith('{"seed"')]
    A = []
    for r in a_prior:
        w, err = A16w[r["seed"]]
        A.append({"seed": r["seed"], "champ16w": w, "err_w": err,
                  "champ8096": r["champ16w8096"], "embed": r["embed_59db4251"]})

    def rule(xkey, ykey, label):
        leads, deltas = 0, {"A": [], "B": []}
        for fam, rowsf in (("A", A), ("B", B)):
            for r in rowsf:
                a, b = r.get(xkey), r.get(ykey)
                if a is None or b is None:
                    continue
                if a > b:
                    leads += 1
                deltas[fam].append(a - b)
        means = {f: sum(d) / len(d) for f, d in deltas.items() if d}
        ok = leads >= 12 and all(m > 0.0005 for m in means.values())
        return {"pair": label, "leads_of_16": leads,
                "mean_delta_per_family": {f: round(m, 6) for f, m in means.items()},
                "arm_rule": f"{label}: {'better' if ok else 'NO detectable arm difference'}"}

    verdicts = [rule("champ16w", "champ8096", "16w(3090) vs 8096"),
                rule("champ8096", "champ16w", "8096 vs 16w(3090)"),
                rule("champ16w", "embed", "16w(3090) vs embed"),
                rule("champ8096", "embed", "8096 vs embed")]
    ts["end_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    with OUT.open("a") as out:
        out.write(json.dumps({"verdicts": verdicts, "window": ts,
                              "note": "family-A rows for champ16w are post-hoc on a "
                                      "burned pool (labelled); embed/8096 family-A rows "
                                      "are the 16-closeout first-use numbers"}) + "\n")
    for v in verdicts:
        print(v, flush=True)
    print("window:", ts)


if __name__ == "__main__":
    main()
