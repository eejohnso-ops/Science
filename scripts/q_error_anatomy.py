#!/usr/bin/env python3
"""Q1: sdssq error anatomy - is the champion's remaining ~1% headroom or label noise?

The 8096-arm champion (md5 8290667b, raw 0.991641) beat the seed embed on
8/8 family-A seeds; the open question is what the residual AP loss IS.
This pass (exploratory - family A is burned for exploration, rule per
correction 23) grades the champion on three family-A splits, then:

  - lists the QSOs buried lowest and the stars ranked highest (the objects
    actually paying the loss), with their 20 contract features;
  - profiles both error populations against clean populations (colors,
    model-vs-psf differences, magnitude, errors);
  - reports a label-noise indicator: overlap of the two error populations
    with the CLEAN opposite class (if buried QSOs sit deep inside the
    stellar locus, they are candidates for spectro mislabel/contamination,
    i.e. headroom is capped by the labels, not the model).

Output: results/night16/error_anatomy.md (+ per-object jsonl). CPU: three
full fits+orders, single worker, nice'd by the queue runner.
"""
import importlib.util
import json
import pathlib
import statistics
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
VERIFY = ROOT / "goals/sdssq-16/checks/verify.py"
CHAMP = ROOT / "results/night16/champion_b49_0p9916.py"
SEEDS = [20270111, 20270112, 20270113]
OUT_MD = ROOT / "results/night16/error_anatomy.md"
OUT_JL = ROOT / "results/night16/error_anatomy.jsonl"


def load_verify(seed_split):
    src = VERIFY.read_text()
    src = src.replace("SEED_SPLIT = 20261220", f"SEED_SPLIT = {seed_split}")
    BASE = ROOT / "goals/_q_anatomy_tmp/checks"
    BASE.mkdir(parents=True, exist_ok=True)
    p = BASE / f"verify_{seed_split}.py"
    p.write_text(src)
    spec = importlib.util.spec_from_file_location(f"v{seed_split}", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def feats(o):
    c = {k: o[k] for k in ("u", "g", "r", "i", "z")}
    c["ug"] = o["u"] - o["g"]
    c["gr"] = o["g"] - o["r"]
    c["ri"] = o["r"] - o["i"]
    c["iz"] = o["i"] - o["z"]
    c["dpu"] = o["pu"] - o["u"]
    c["dpg"] = o["pg"] - o["g"]
    c["dpr"] = o["pr"] - o["r"]
    c["mag_err"] = (o["ue"] + o["ge"] + o["re"]) / 3.0
    return c


KEYS = ("ug", "gr", "ri", "iz", "r", "dpu", "dpg", "dpr", "mag_err")


def main():
    t0 = time.time()
    out = []
    ns = {}
    exec(compile(CHAMP.read_text(), "champ", "exec"), ns)
    rank = ns["rank"]
    for seed in SEEDS:
        v = load_verify(seed)
        train, test, y = v.load_split()
        order = rank([[o, lb] for o, lb in train], test)
        pos_rank = {i: k for k, i in enumerate(order)}   # 0-based rank in ranking
        npos = sum(y)
        # per-positive AP contribution; loss_i = (1 - precision_at_i)/npos
        tp = 0
        contribs = {}
        for k, i in enumerate(order, 1):
            if y[i]:
                tp += 1
                contribs[i] = (tp / k) / npos
        buried = sorted((i for i in range(len(test)) if y[i]),
                        key=lambda i: -pos_rank[i])[:30]
        hidden = sorted((i for i in range(len(test)) if not y[i]),
                        key=lambda i: pos_rank[i])[:30]
        loss = 1 - sum(contribs.values())
        # profile populations
        prof = {"clean_qso": [], "clean_star": [], "buried_qso": [], "hidden_star": []}
        cleanq = [i for i in range(len(test)) if y[i] and pos_rank[i] < npos * 0.5]
        cleans = [i for i in range(len(test)) if not y[i] and pos_rank[i] > npos * 1.5]
        for tag, ids in (("clean_qso", cleanq[:200]), ("clean_star", cleans[:200]),
                         ("buried_qso", buried), ("hidden_star", hidden)):
            for i in ids:
                prof[tag].append(feats(test[i]))
        rows = []
        for tag in prof:
            rows.append([tag, len(prof[tag])] +
                        [round(statistics.mean(p[k] for p in prof[tag]), 3) if prof[tag] else None
                         for k in KEYS])
        print(f"seed {seed}: loss={loss:.4f}")
        for r in rows:
            print("  ", r)
        for tag, ids in (("clean_qso", cleanq[:50]), ("clean_star", cleans[:50]),
                         ("buried_qso", buried), ("hidden_star", hidden)):
            for i in ids:
                out.append({"seed": seed, "kind": tag, "rank": pos_rank[i],
                            "loss_share": round((1 - contribs.get(i, 1.0)) / max(loss, 1e-9), 4)
                            if y[i] else None,
                            **{k: round(feats(test[i])[k], 4) for k in KEYS}})
    OUT_JL.write_text("\n".join(json.dumps(r) for r in out) + "\n")

    # aggregate summary across seeds
    def agg(kind, k):
        vals = [r[k] for r in out if r["kind"] == kind]
        if not vals:
            return "–"
        return round(statistics.mean(vals), 3), round(statistics.median(vals), 3)

    md = ["# sdssq champion error anatomy (family A: %s)\n" % ", ".join(map(str, SEEDS)),
          "Table: mean/median of contract features per population.\n",
          "| population | n | " + " | ".join(KEYS) + " |",
          "|---|---|" + "---|" * len(KEYS)]
    for kind in ("clean_qso", "clean_star", "buried_qso", "hidden_star"):
        vals = [r for r in out if r["kind"] == kind]
        cells = [str(agg(kind, k)) for k in KEYS]
        md.append(f"| {kind} | {len(vals)} | " + " | ".join(cells) + " |")
    md.append("\nPer-object rows (30 worst-buried QSOs + 30 highest-hidden stars per seed) "
              "in error_anatomy.jsonl.")
    md.append(f"\nGenerated {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}, "
              f"{time.time()-t0:.0f}s, seeds={SEEDS}.")
    OUT_MD.write_text("\n".join(md) + "\n")
    print("wrote", OUT_MD, "and", OUT_JL)


if __name__ == "__main__":
    main()
