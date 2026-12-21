#!/usr/bin/env python3
"""Gaia dr4 ruler: fresh-split re-grade of the Night-12/12b artifacts (correction 23).

WHAT IT MEASURES. Night-12 and Night-12b were graded on SEED_SPLIT 20261221 -
the split whose labels fed every round of structural feedback (correction 14)
and whose ids are committed (correction 12). This re-grades md5-pinned
artifacts on 8 FRESH 50/50 splits of the same pool, the capstone method
applied to the gaia ruler:

  1. sandbox re-grade: the pinned dr4-climb verify module is imported
     unchanged; only its module-level SEED_SPLIT is swapped and _split_cache
     reset. Each artifact runs through verify.run_artifact (loop-kit sandbox,
     cpu_s=120) exactly as in a scored ask; CPU seconds per grade are recorded.
  2. ablation of the 12b champion: per-curve features are computed ONCE with
     the champion's own extract_features, then the champion's own unmodified
     rank() is called with extract_features swapped for a cache lookup and
     FEATURES narrowed. Emulated AP is checked equal to the sandbox AP on
     every split before any ablation is reported.
  3. period recovery: the champion's searched period vs the DR4 catalogue
     period (dr4_pf / dr4_p1_o) of the same source, and the AP of ranking by
     the true DR4 period (the label is DR4's mode assignment).

DISCLOSED LIMITS. Same object pool, same MANIFEST-pinned series bytes - this
tests split-level selection, not generalization to new stars. Train curves
carry no labels under this contract, so object overlap between splits does
not leak labels; per-split variation is mostly test-composition noise. Eight
seeds give a spread, not a confidence interval.

Usage: python3 scripts/gaia_freshsplit.py [--out results/night12b/freshsplit.txt]
"""
import argparse
import concurrent.futures as cf
import csv
import hashlib
import importlib.util
import os
import pathlib
import random
import re
import resource
import shutil
import statistics
import tempfile
from multiprocessing import Pool

ROOT = pathlib.Path(__file__).resolve().parent.parent
VERIFY = ROOT / "goals/rrlyrae-modes-dr4-climb/checks/verify.py"
SEED_MD = ROOT / "goals/rrlyrae-modes-dr4-climb/seed.md"
GRADED = 20261221
FRESH = [20261231 + k for k in range(8)]   # never used by any goal (dr4 family: 20261221, E2: 20261222)

ARTIFACTS = {  # label -> (path or None for the seed embed, expected md5)
    "champ12b": (ROOT / "results/night12b/champion_ac954c89.py", "ac954c8968ff083a13de156db2e7e653"),
    "incumbent": (None, "bd8842fed04de766db3daab3502865be"),   # fenced block embedded in the climb seed
    "night8D": (ROOT / "results/night8/best/rank.py", "e0e5934cc66f682546e160a33ac182dc"),
    "champ12": (ROOT / "results/night12/champion_b4bf5b69.py", "b4bf5b69aa337083b246cdbfe9d59455"),
    "night6best": (ROOT / "results/night6/best/rank.py", None),
    "champ13": (ROOT / "results/night13/champion_8aeb6411.py", "8aeb6411b4b264988c94ff409c1357d7"),
    "authorN1": (ROOT / "results/night13/author_nharm1_variant.py", None),
}
PERIOD_DERIVED = ["period", "amp1", "h_ratio", "h3_ratio", "amp_norm", "bin_var", "grad_asym"]


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


V = load(VERIFY, "verify_dr4_climb")
POOL = V.load_pool()
MIX = int(hashlib.md5(V.SERIES.read_bytes()).hexdigest()[:12], 16)
_TMP = pathlib.Path(tempfile.mkdtemp(prefix="gaia_freshsplit_"))


def artifact_path(label):
    path, want = ARTIFACTS[label]
    if path is None:
        blocks = re.findall(r"```python\n(.*?)```", SEED_MD.read_text(encoding="utf-8"), re.S)
        path = _TMP / "incumbent.py"
        path.write_text(max(blocks, key=len), encoding="utf-8")
    if want and hashlib.md5(path.read_bytes()).hexdigest() != want:
        raise SystemExit(f"{label}: md5 mismatch at {path}")
    return path


def split(seed):
    """Same md5-mixed shuffle as verify.load_split, returning pool indices."""
    ids = list(range(len(POOL)))
    random.Random(seed ^ MIX).shuffle(ids)
    h = len(ids) // 2
    return sorted(ids[:h]), sorted(ids[h:])


def sandbox_grade(job):
    label, path, seed = job
    V.SEED_SPLIT, V._split_cache = seed, None
    train, test, y = V.load_split()
    d = tempfile.mkdtemp()
    p = pathlib.Path(d) / "rank.py"
    shutil.copy(path, p)
    r0 = resource.getrusage(resource.RUSAGE_CHILDREN)
    order, err = V.run_artifact(p, train, test)
    r1 = resource.getrusage(resource.RUSAGE_CHILDREN)
    shutil.rmtree(d)
    cpu = (r1.ru_utime - r0.ru_utime) + (r1.ru_stime - r0.ru_stime)
    return label, seed, (V.average_precision(order, y) if order else None), err, cpu


_MODS = {}


def _features(job):
    path, idx = job
    if path not in _MODS:
        _MODS[path] = load(path, "feat_" + str(len(_MODS)))
    c = POOL[idx]
    return idx, _MODS[path].extract_features([c[0], c[1], c[2]])


def emulate(mod, cache, seed, features=None):
    tr_i, te_i = split(seed)
    tr, te = [POOL[i] for i in tr_i], [POOL[i] for i in te_i]
    lookup = {id(c): cache[i] for i, c in zip(tr_i + te_i, tr + te)}
    ef, F = mod.extract_features, list(mod.FEATURES)
    mod.extract_features = lambda c: lookup[id(c)]
    if features is not None:
        mod.FEATURES[:] = features
    try:
        order = mod.rank(tr, te)
    finally:
        mod.extract_features = ef
        mod.FEATURES[:] = F
    return V.average_precision(order, [c[3] for c in te])


def dr4_periods():
    """DR4 catalogue period per pool entry, in load_pool order."""
    period = {}
    with V.MODES.open() as f:
        for r in csv.DictReader(f):
            pf, p1 = r["dr4_pf"].strip(), r["dr4_p1_o"].strip()
            if pf and p1:
                continue
            if pf or p1:
                period[r["dr1_source_id"]] = float(pf or p1)
    n_ep = {}
    with V.SERIES.open() as f:
        for r in V.csv_rows(f):
            if r["rejected_by_variability_processing"].strip().lower() == "true":
                continue
            try:
                flux, ferr = float(r["g_flux"]), float(r["g_flux_error"])
            except ValueError:
                continue
            if flux > 0 and ferr > 0:
                n_ep[r["source_id"]] = n_ep.get(r["source_id"], 0) + 1
    sids = [s for s in sorted(n_ep) if s in period and n_ep[s] >= V.MIN_EPOCHS]
    if len(sids) != len(POOL):
        raise SystemExit("source-id reconstruction does not match load_pool")
    return [period[s] for s in sids]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=str(ROOT / "results/night12b/freshsplit.txt"))
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--seeds", type=int, nargs="+", default=None,
                    help="override FRESH (default 20261231-38 are BURNED: published by "
                         "correction 23). The reserved holdout is --seeds 20270101 "
                         "20270102 ... 20270108: use ONCE, only to validate a scored "
                         "gaia claim, and disclose the output.")
    a = ap.parse_args()
    global FRESH
    if a.seeds:
        FRESH = list(a.seeds)
    seeds = [GRADED] + FRESH
    paths = {k: artifact_path(k) for k in ARTIFACTS}
    out = []
    say = lambda s="": (print(s, flush=True), out.append(s))

    say(f"pool {len(POOL)} curves; graded split {GRADED}; fresh {FRESH[0]}..{FRESH[-1]}")
    say(f"verify: {VERIFY.relative_to(ROOT)} (only SEED_SPLIT swapped); sandbox cpu_s=120")
    for k, p in paths.items():
        say(f"  {k:10s} md5 {hashlib.md5(p.read_bytes()).hexdigest()}  {sum(1 for _ in open(p))} lines")
    say()

    jobs = [(k, str(paths[k]), s) for k in ARTIFACTS for s in seeds]
    with cf.ProcessPoolExecutor(max_workers=a.workers) as ex:
        res = list(ex.map(sandbox_grade, jobs))
    ap_ = {(k, s): v for k, s, v, _e, _c in res}
    say("1. SANDBOX RE-GRADE (raw AP; * = graded split)")
    say("   seed       " + "".join(f"{k:>11s}" for k in ARTIFACTS))
    for s in seeds:
        say(f"   {s}{'*' if s == GRADED else ' '} " + "".join(
            f"{ap_[(k, s)]:11.6f}" if ap_[(k, s)] is not None else f"{'ERR':>11s}" for k in ARTIFACTS))
    for k, s, v, e, _c in res:
        if e:
            say(f"   error {k} {s}: {e}")
    say("   fresh mean " + "".join(f"{statistics.mean(ap_[(k, s)] for s in FRESH):11.4f}" for k in ARTIFACTS))
    say("   fresh min  " + "".join(f"{min(ap_[(k, s)] for s in FRESH):11.4f}" for k in ARTIFACTS))
    say("   fresh max  " + "".join(f"{max(ap_[(k, s)] for s in FRESH):11.4f}" for k in ARTIFACTS))
    say("   fresh sd   " + "".join(f"{statistics.stdev(ap_[(k, s)] for s in FRESH):11.4f}" for k in ARTIFACTS))
    say("   >=0.9700   " + "".join(f"{sum(ap_[(k, s)] >= 0.97 for s in FRESH):9d}/8" for k in ARTIFACTS))
    say("   >=0.9500   " + "".join(f"{sum(ap_[(k, s)] >= 0.95 for s in FRESH):9d}/8" for k in ARTIFACTS))
    cpu = {}
    for k, _s, _v, _e, c in res:
        cpu.setdefault(k, []).append(c)
    say("   cpu s/grade" + "".join(f"{min(cpu[k]):6.0f}-{max(cpu[k]):<4.0f}" for k in ARTIFACTS))
    d = [ap_[("champ12b", s)] - ap_[("incumbent", s)] for s in FRESH]
    say(f"   paired champ12b - incumbent: graded {ap_[('champ12b', GRADED)] - ap_[('incumbent', GRADED)]:+.4f}; "
        f"fresh mean {statistics.mean(d):+.4f} (sd {statistics.stdev(d):.4f}), "
        f"champ12b ahead on {sum(x > 0 for x in d)}/8")
    say()

    with Pool(min(24, os.cpu_count() or 4)) as p:
        cache = dict(p.map(_features, [(str(paths["champ12b"]), i) for i in range(len(POOL))], chunksize=20))
    C = load(paths["champ12b"], "champ12b_emul")
    for s in seeds:
        e = emulate(C, cache, s)
        if abs(e - ap_[("champ12b", s)]) > 1e-12:
            raise SystemExit(f"emulation mismatch on {s}: {e} vs {ap_[('champ12b', s)]}")
    full = list(C.FEATURES)
    variants = [("all 13 features (as shipped)", full),
                ("minus 7 period-derived", [f for f in full if f not in PERIOD_DERIVED]),
                ("minus the period value only", [f for f in full if f != "period"])]
    say("2. CHAMPION-12b ABLATION (its own rank(); emulation == sandbox AP on all 9 splits)")
    say(f"   period-derived = {', '.join(PERIOD_DERIVED)}")
    for name, F in variants:
        aps = [emulate(C, cache, s, F) for s in seeds]
        say(f"   {name:32s} graded {aps[0]:.4f}  fresh mean {statistics.mean(aps[1:]):.4f} "
            f"(min {min(aps[1:]):.4f}, max {max(aps[1:]):.4f})")
    say()

    P = dr4_periods()
    found = [cache[i]["period"] for i in range(len(POOL))]
    say("3. PERIOD RECOVERY (champion's searched period vs DR4 catalogue period, whole pool)")
    for cls, nm in ((0, "RRab"), (1, "RRc")):
        idx = [i for i in range(len(POOL)) if POOL[i][3] == cls]
        ok = sum(abs(found[i] - P[i]) / P[i] < 0.01 for i in idx)
        say(f"   {nm:4s} within 1%: {ok}/{len(idx)} = {ok / len(idx):.3f}")
    _tr, te = split(GRADED)
    y = [POOL[i][3] for i in te]
    say(f"   graded test, rank by TRUE DR4 period ascending: AP "
        f"{V.average_precision(sorted(range(len(te)), key=lambda j: P[te[j]]), y):.4f}")
    say(f"   graded test, rank by champion's found period ascending: AP "
        f"{V.average_precision(sorted(range(len(te)), key=lambda j: found[te[j]]), y):.4f}")

    pathlib.Path(a.out).write_text("\n".join(out) + "\n")
    shutil.rmtree(_TMP, ignore_errors=True)
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
