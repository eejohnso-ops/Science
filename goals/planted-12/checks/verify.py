#!/usr/bin/env python3
"""Verifier for goal 12 (planted-mechanism ruler): synthetic labels over
the pinned sdssq feature pool. Labels are NOT the spectroscopic class:
they come from the LOCKED planted rule in scripts/planted_rule.py
(sin(u-g) + (g-r)x(pr-r) interaction + (i-z) + seeded N(0,0.45) noise,
threshold at pool median). Feature bytes, md5 guard, sandbox, grading
code: identical to the goal-11 ruler.

Goal-11 clone of goals/sdssq-10/checks/verify.py. Changes: header,
AP_PASS per the pre-registered rule bar11 = midpoint(recipe11, champ10)
= midpoint(0.988585, 0.989952), and the sandbox memory cap raised to
32 GiB per the locked harness-sweep resource philosophy (RAM generous,
CPU strict at 240 s unchanged). Grading code otherwise byte-identical.
per the Night-0-locked rule bar10 = max(0.9800, champion9 + 0.010) =
0.9907, and the single-stat comment corrected per correction 17
(direction-aware single stats DO exceed the floor: u-g ascending 0.881).


No planted signals anywhere. The graded data is entirely real:
  - rows:    data/dr16q/sdssq_series.csv (SDSS DR17 SkyServer
             SpecPhotoAll; class='QSO' / class='STAR' SPECTROSCOPIC
             labels; deterministic objID-mod sampling; shared cuts on
             both classes; fetched by scripts/fetch_sdssq.py and
             md5-manifested in data/dr16q/MANIFEST)
  - the series file is LOCAL-only (never committed, rule 5 in the
             public-repo era): secrecy of the split lives at the
             filesystem layer; the md5 that seeds the split is public
             in the MANIFEST, so an artifact that could READ the file
             could rebuild everything - see anchor notes.

Task: rank the hidden test objects by QSO-likeness, most QSO-like first.

Contract: rank(train, test) -> permutation of 0..n-1.
train = list of [obj_dict, label] pairs (label 1 = QSO, 0 = STAR - the
TRAINING half's labels are given; the graded test half's are not).
test = list of obj_dict. Objects are dicts of floats: model mags
u,g,r,i,z + errors (ue..ze), psf mags pu..pz + errors (pue..pze).
NOT provided: position, spectroscopic redshift, anything else.
Redshift is QA metadata in the series and never crosses the contract
boundary (loader drops it; anchors prove it).

Data hygiene (disclosed): rows deduplicate to unique objID; objIDs seen
with BOTH labels (same photometric object, conflicting spectra) are
dropped as ambiguous.

Scoring:
  raw   = average precision (step formula) of rank()'s order vs hidden
          labels (QSO = relevant).
  SCORE = (raw - FLOOR) / (AP_PASS - FLOOR), clipped to [0, 1],
          FLOOR = QSO prevalence in the hidden test half. exit 0 iff
          raw >= AP_PASS.

Split seed is md5-mixed with the data file (same scheme as the gaia
ladder). Import policy: loop-kit sandbox (check_imports + run_artifact).
Anchors: scripts/calibrate_sdssq.py. NOTE: the seal is an import POLICY,
not containment - attribute chains on allow-listed modules reach the
filesystem, and the series file carries all labels; the policy deters
and names shortcuts; label-sensitive rulers need OS-level isolation.
"""
import hashlib
import os
import pathlib
import random
import sys

LOOP_KIT = os.environ.get("LOOP_KIT") or str(pathlib.Path(__file__).resolve().parents[4] / "loop-kit")
if LOOP_KIT not in sys.path:
    sys.path.insert(0, LOOP_KIT)
import sandbox  # noqa: E402

# ---------------------------------------------------------------- constants

GOAL_DIR = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = GOAL_DIR.parent.parent / "data" / "dr16q"
SERIES = DATA_DIR / "sdssq_series.csv"

ALLOWED = sandbox.DEFAULT_ALLOW

SEED_SPLIT = 20261225   # sdssq first-generation split (pre-registered 2026-12-20); md5-mixed

FEATS = ["u", "g", "r", "i", "z", "ue", "ge", "re", "ie", "ze",
         "pu", "pg", "pr", "pi", "pz", "pue", "pge", "pre", "pie", "pze"]

AP_PASS = 0.8200   # goal-11 bar = round(midpoint(0.988585,
                   # 0.989952), 4) per the rule locked 2026-12-20 before
                   # any goal-11 ask: recipe11 = prose-disclosure probe
                   # (scripts/recipe11_probe.py, faithful transcription
                   # of the disclosed Night-10 mechanism, one shot after
                   # fixing the author's tree-routing typo, disclosed);
                   # champ10 = arm W champion raw 0.989952 (Night-10).
                   # 4 dp per ladder precedent; midpoint 0.989269 -> bar
                   # 0.9893 SITS ABOVE the midpoint by 0.00003 (rounded
                   # up); disclosed rounding direction.
REFERENCE_AP = 0.8000  # raw AP of reference/reference_sdssq.py (plain
                       # logistic, 11 features) measured through the
                       # full sandbox path 2026-12-20; quoted in seed.md

# ---------------------------------------------------------------- load+split

_split_cache = None


def load_pool():
    """Unique-objID labeled rows: (obj_dict, y) ascending by objID.

    Drops objIDs whose spectra disagree (same photometric object labeled
    both STAR and QSO). Feature floats must all parse; rows with holes in
    the contract features are dropped.
    """
    with SERIES.open() as f:
        header = next(f).strip().split(",")
        raw = []
        for line in f:
            vals = line.rstrip("\n").split(",")
            if len(vals) != len(header):
                continue
            r = dict(zip(header, vals))
            try:
                obj = {k: float(r[k]) for k in FEATS}
            except ValueError:
                continue
            raw.append((r["objid"], obj, int(r["y"])))
    by_id = {}
    conflict = set()
    for objid, obj, y in raw:
        if objid in by_id:
            if by_id[objid][1] != y:
                conflict.add(objid)
        else:
            by_id[objid] = (objid, y, obj)
    objs = [by_id[k][2] for k in sorted(by_id) if k not in conflict]
    # PLANTED labels v2 (mechanism locked pre-calibration in
    # scripts/planted_rule.py; v1 retired by measurement): the pinned
    # rule = 1.10*sin(2.5*(u-g)) - 0.85*(g-r)*(pr-r) + 0.45*(i-z)
    #   + 0.90*z(log1p(n_nb)) + Normal(0,0.55) seeded 20261224 (pool
    # order); n_nb = pool-wide 3x3x3-block count in (u-g,g-r,i-z) grid,
    # cells 0.06 mag; label = s > pool median. Inline here to match
    # scripts/planted_rule.py byte-for-byte in semantics.
    import math as _m
    from collections import Counter as _C
    _CELL = 0.06
    def _k(c, dx, dy, dz):
        return (int(_m.floor((c[0] + dx * _CELL) / _CELL)),
                int(_m.floor((c[1] + dy * _CELL) / _CELL)),
                int(_m.floor((c[2] + dz * _CELL) / _CELL)))
    _cols = [(o["u"] - o["g"], o["g"] - o["r"], o["i"] - o["z"]) for o in objs]
    _cnt = _C(_k(c, 0, 0, 0) for c in _cols)
    _lg = [_m.log1p(sum(_cnt[_k(c, dx, dy, dz)]
                        for dx in (-1, 0, 1) for dy in (-1, 0, 1)
                        for dz in (-1, 0, 1)) - 1) for c in _cols]
    _mu = sum(_lg) / len(_lg)
    _sd = (sum((x - _mu) ** 2 for x in _lg) / len(_lg)) ** 0.5
    _rng = random.Random(20261224)
    _s = [1.10 * _m.sin(2.5 * (o["u"] - o["g"]))
          - 0.85 * (o["g"] - o["r"]) * (o["pr"] - o["r"])
          + 0.45 * (o["i"] - o["z"])
          + 0.90 * ((l - _mu) / _sd)
          + _rng.gauss(0.0, 0.55)
          for o, l in zip(objs, _lg)]
    _med = sorted(_s)[len(_s) // 2]
    pool = [(o, 1 if si > _med else 0) for o, si in zip(objs, _s)]
    return pool


def load_split():
    """Seeded md5-mixed 50/50 split. Returns (train, test, y_test)."""
    global _split_cache
    if _split_cache is not None:
        return _split_cache
    pool = load_pool()
    actual = hashlib.md5(SERIES.read_bytes()).hexdigest()
    # Loud guard: the graded split derives from the MANIFEST-pinned
    # bytes; a changed file silently changes the split and every number.
    manifest = DATA_DIR / "MANIFEST"
    pinned = None
    if manifest.exists():
        for line in manifest.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) >= 2 and parts[0].startswith(
                    "c6231766") and "sdssq_series.csv" in line:
                pinned = parts[0]
            elif len(parts) >= 2 and len(parts[0]) == 32 and \
                    parts[1] == "sdssq_series.csv":
                pinned = parts[0]
    if pinned and actual != pinned:
        raise SystemExit(
            f"verify.py: sdssq_series.csv md5 {actual} != MANIFEST-pinned"
            f" {pinned}.\nThe graded split derives from the pinned bytes;"
            " grading now would silently use a DIFFERENT split.\nRefetch"
            " via scripts/fetch_sdssq.py (deterministic) or re-pin and"
            " void every historical number on this data.")
    mix = int(actual[:12], 16)
    ids = list(range(len(pool)))
    rng = random.Random(SEED_SPLIT ^ mix)
    rng.shuffle(ids)
    half = len(ids) // 2
    train_idx, test_idx = sorted(ids[:half]), sorted(ids[half:])
    train = [[pool[i][0], pool[i][1]] for i in train_idx]
    test = [pool[i][0] for i in test_idx]
    y_test = [pool[i][1] for i in test_idx]
    _split_cache = (train, test, y_test)
    return _split_cache


# ---------------------------------------------------------------- scoring

def average_precision(order, y):
    n_rel = sum(y)
    tp = 0
    total = 0.0
    for k, idx in enumerate(order, 1):
        if y[idx] == 1:
            tp += 1
            total += tp / k
    return total / n_rel


# ---------------------------------------------------------------- layers

def run_artifact(rank_path, train, test):
    run = sandbox.run_artifact(rank_path, "rank", args=[train, test],
                               allow=ALLOWED, cpu_s=240, mem_mb=32768)
    if run.ok:
        return run.result, None
    if run.timed_out:
        return None, ("runtime: wall timeout - the 240 s CPU limit plus slack "
                      "ran out; keep your feature work cheap (SGD over the "
                      "~8k training objects is near the budget already)")
    reason = "runtime: " + (run.error or f"child exit {run.returncode}")
    if run.returncode is not None and run.returncode < 0:
        reason = ("runtime: artifact process killed with no output - most likely "
                  "it exceeded the 240 s CPU or 2 GiB memory limit; keep any "
                  "neighbor / tree machinery cheap")
    return None, reason


def contract_ok(order, n):
    return (isinstance(order, list) and len(order) == n
            and all(isinstance(x, int) for x in order)
            and sorted(order) == list(range(n)))


# ---------------------------------------------------------------- feedback

def _stats(obj):
    return [obj["r"], obj["u"] - obj["g"], obj["g"] - obj["r"],
            obj["r"] - obj["i"], obj["i"] - obj["z"], obj["r"] - obj["pr"]]


def _profile(objs):
    n = len(objs)
    cols = [sum(s[j] for s in (_stats(o) for o in objs)) / n
            for j in range(6)]
    return "[" + " ".join(f"{c:9.4f}" for c in cols) + "]"


def structural_feedback(order, test, y_test, ap, floor):
    lines = [f"raw AP={ap:.6f}  pass bar={AP_PASS:.4f}  "
             f"prevalence floor={floor:.4f}"]
    if REFERENCE_AP is not None:
        lines[-1] += f"  reference={REFERENCE_AP:.4f}"
    base = []
    # Single stats on this ruler are DIRECTION-SENSITIVE and several
    # exceed the floor (u-g ascending 0.881, r descending 0.772 - see
    # correction 17; the goal-9 comment claiming otherwise was wrong).
    # Exposing these numbers is honest and gifts no route to 0.99.
    for name, keyf in (("u-g", lambda o: o["u"] - o["g"]),
                       ("g-r", lambda o: o["g"] - o["r"]),
                       ("r-i", lambda o: o["r"] - o["i"]),
                       ("i-z", lambda o: o["i"] - o["z"]),
                       ("r", lambda o: o["r"]),
                       ("r-psfr", lambda o: o["r"] - o["pr"])):
        vals = [keyf(o) for o in test]
        for direction, sym in ((1, "^"), (-1, "v")):
            base.append(
                f"{name}{sym} "
                f"{average_precision(sorted(range(len(test)), key=lambda i: direction * vals[i]), y_test):.3f}")
    lines.append("single stat AP: " + "  ".join(base))
    top = order[:50]
    tp = sum(1 for i in top if y_test[i] == 1)
    lines.append(f"top-50 returned: {tp} QSO / {50 - tp} star")
    qso = [test[i] for i in range(len(test)) if y_test[i] == 1]
    star = [test[i] for i in range(len(test)) if y_test[i] == 0]
    lines.append("profiles [r u-g g-r r-i i-z r-psfr]:")
    fp = [test[i] for i in top if y_test[i] == 0]
    tpr = [test[i] for i in top if y_test[i] == 1]
    if fp:
        lines.append(f"  your first 10 FALSE:   {_profile(fp[:10])}")
    if tpr:
        lines.append(f"  your first 10 correct: {_profile(tpr[:10])}")
    lines.append(f"  QSO mean:     {_profile(qso)}")
    lines.append(f"  star mean:    {_profile(star)}")
    return lines


# ---------------------------------------------------------------- main

def main():
    rank = pathlib.Path("rank.py")
    if not rank.exists():
        print("contract: rank.py missing - reply with exactly one fenced "
              "block containing the whole file")
        print("SCORE: 0.00")
        return 1
    src = rank.read_text(encoding="utf-8", errors="replace")
    try:
        bad = sandbox.check_imports(src, ALLOWED)
    except SyntaxError as e:
        print(f"syntax: {e.msg} (line {e.lineno})")
        print("SCORE: 0.00")
        return 1
    if bad:
        for name in bad[:8]:
            print(f"policy: import {name!r} is not allowed")
        print("allowed modules: " + " ".join(sorted(ALLOWED)))
        print("SCORE: 0.00")
        return 1

    train, test, y_test = load_split()
    order, err = run_artifact(rank.resolve(), train, test)
    if err:
        print(err)
        print("SCORE: 0.00")
        return 1
    if not contract_ok(order, len(test)):
        print(f"contract: rank(train_objs, test_objs) must return a "
              f"permutation of 0..{len(test) - 1} (list of ints, each exactly "
              f"once, most-QSO-like first); got {type(order).__name__}"
              f" of length {len(order) if isinstance(order, list) else '?'}")
        print("SCORE: 0.00")
        return 1

    floor = sum(y_test) / len(y_test)
    ap = average_precision(order, y_test)
    for line in structural_feedback(order, test, y_test, ap, floor):
        print(line)
    score = max(0.0, min(1.0, (ap - floor) / (AP_PASS - floor)))
    print(f"SCORE: {score:.4f}")
    return 0 if ap + 1e-9 >= AP_PASS else 1


if __name__ == "__main__":
    sys.exit(main())
