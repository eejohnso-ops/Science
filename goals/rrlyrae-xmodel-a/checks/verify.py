#!/usr/bin/env python3
"""Verifier for the rrlyrae-modes-dr4-fuse goal (arm D): goal 4's ruler
(same labels, same split, same reference) with the bar raised to 0.9700 -
can the loop REALIZE a disclosed, verified fusion recipe without seeing
its author's code?

(Header corrected 2026-12-19 after external review: this file was cloned
from dr4-climb and its opening paragraph + anchor pointer were stale -
behavior unchanged.)

No planted signals anywhere. The graded data is entirely real:
  - curves:  data/gaia/series.csv  (Gaia DR1 epoch G photometry, 354 d
             baselines, ~25-230 sparse epochs; the same real pool as the
             rrlyrae-modes goal, unmodified)
  - labels:  data/gaia/mode_crossmatch.csv (Gaia DR4 variability pipeline:
             fundamental period pf -> RRab; first-overtone period p1_o ->
             RRc; keyed by DR1 source via the dr1->dr2->dr3->dr4
             neighbourhood chain, fetched by scripts/fetch_release_modes.py
             and md5-manifested). DR4 is the CLEANER referee: the night-3
             champion's disagreement set was shown to be ~8x enriched in
             labels the survey itself later changed. Stars whose DR4
             solution is two-mode (BOTH) are dropped - ambiguous truth.

Task: rank the hidden test curves first-overtone-like (RRc) first. Same
physics as rrlyrae-modes; the difference is label quality and a bar set
above the night-3 champion (refinement problem, not rediscovery).

Scoring:
  raw   = average precision (step formula) of rank()'s order vs hidden mode
          labels (RRc = relevant).
  SCORE = (raw - FLOOR) / (AP_PASS - FLOOR), clipped to [0, 1],
          FLOOR = RRc prevalence. exit 0 iff raw >= AP_PASS.

Split seeds are md5-mixed with the data file (same as goal 2). Import
policy: loop-kit sandbox (check_imports + run_artifact). Anchors:
scripts/calibrate_modes_dr4_fuse.py. NOTE (post-review): the seal is an
import POLICY, not containment - attribute chains on allow-listed modules
(random._os, typing.sys) reach the filesystem, and the hidden label files
would let an artifact rebuild this exact split. The policy deters and
names shortcuts; label-sensitive rulers need OS-level isolation.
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
DATA_DIR = GOAL_DIR.parent.parent / "data" / "gaia"
SERIES = DATA_DIR / "series.csv"
MODES = DATA_DIR / "mode_crossmatch.csv"

ALLOWED = sandbox.DEFAULT_ALLOW

SEED_SPLIT = 20261222  # E2 third-generation split (pre-registered 2026-12-19)      # NEW split (not goal 3's hidden half); md5-mixed
MIN_EPOCHS = 25

AP_PASS = 0.9520  # E2 bar, set pre-launch from the 20261222 ladder
                          # (pre-launch ladder, xmodel_presplit: ref 0.8754,
                          # champion 0.9101, B 0.9423, D 0.9565; bar between
                          # B and D). STOP RULE differs from the later goals
                          # (round-4 fix, round-5 correction of it; round 3's
                          # "matching goal 8's arm-D regime" was wrong): E2
                          # sets NO min_iterations, so persist stops at end of
                          # the first round containing a pass = time to first
                          # pass. Goals 5-8 (warm, climb, hint, fuse) set
                          # min_iterations=40 and kept asking post-pass;
                          # goals 1-4 (incl. dr4 arm A) do not. Pass-freeze
                          # nudge exists but never fired into a scored ask
                          # here. [Origin fix (round 5): the no-pass-feedback
                          # text this replaces was copied from dr4-climb's
                          # comment (1b52ccd) at E2 creation (c6c5dd0) - it
                          # was TRUE for climb (live failure feedback all 40
                          # asks) and wrong only for E2; round 2 did not
                          # introduce it.]
REFERENCE_AP = 0.875417   # E2: raw AP of reference/reference_mode.py under
                          # DR4 labels, measured through the full sandbox path.

# ---------------------------------------------------------------- load+split

_split_cache = None


def load_pool():
    """Curves with confirmed single-mode DR4 labels, by source_id ascending.

    Drops ambiguous sources (DR4 two-mode solutions), rejected rows,
    non-positive fluxes, and curves with < MIN_EPOCHS clean epochs.
    """
    mode = {}
    with MODES.open() as f:
        for r in csv_rows(f):
            pf, p1 = r["dr4_pf"].strip(), r["dr4_p1_o"].strip()
            if pf and p1:                        # two-mode solution: ambiguous
                continue
            if pf:
                mode[r["dr1_source_id"]] = 0      # RRab
            elif p1:
                mode[r["dr1_source_id"]] = 1      # RRc
    per = {}
    with SERIES.open() as f:
        for r in csv_rows(f):
            if r["rejected_by_variability_processing"].strip().lower() == "true":
                continue
            try:
                flux = float(r["g_flux"])
                ferr = float(r["g_flux_error"])
            except ValueError:
                continue
            if flux <= 0 or ferr <= 0:
                continue
            sid = r["source_id"]
            per.setdefault(sid, []).append(
                (float(r["observation_time"]), float(r["g_magnitude"]),
                 1.0857 * ferr / flux))
    pool = []
    for sid in sorted(per):
        if sid not in mode:
            continue
        pts = sorted(per[sid])
        if len(pts) >= MIN_EPOCHS:
            t0 = pts[0][0]
            pool.append(([p[0] - t0 for p in pts],
                         [p[1] for p in pts], [p[2] for p in pts],
                         mode[sid]))
    return pool


def csv_rows(f):
    header = next(f).strip().split(",")
    for line in f:
        vals = line.rstrip("\n").split(",")
        if len(vals) == len(header):
            yield dict(zip(header, vals))


def load_split():
    """Seeded md5-mixed 50/50 split. Returns (train, test, y_test)."""
    global _split_cache
    if _split_cache is not None:
        return _split_cache
    pool = load_pool()
    series_bytes = SERIES.read_bytes()
    actual = hashlib.md5(series_bytes).hexdigest()
    # Loud guard (round-2 review): the committed split
    # (data/gaia/split_source_ids_20261221.csv) was derived from the
    # MANIFEST-pinned bytes of series.csv. A re-fetch differing by one
    # byte silently changes the split seed and every historical number.
    manifest = DATA_DIR / "MANIFEST"
    pinned = None
    if manifest.exists():
        for line in manifest.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) == 2 and parts[1] == "series.csv":
                pinned = parts[0]
    if pinned and actual != pinned:
        raise SystemExit(
            f"verify.py: series.csv md5 {actual} != MANIFEST-pinned {pinned}.\n"
            "The graded split derives from the pinned bytes; grading now would "
            "silently use a DIFFERENT split.\nRestore the pinned fetch, or "
            "regenerate via scripts/dump_split_ids.py and void every historical "
            "number on this data.")
    mix = int(actual[:12], 16)
    ids = list(range(len(pool)))
    rng = random.Random(SEED_SPLIT ^ mix)
    rng.shuffle(ids)
    half = len(ids) // 2
    train_idx, test_idx = sorted(ids[:half]), sorted(ids[half:])
    train = [list(p[:3]) for p in (pool[i] for i in train_idx)]
    test = [list(p[:3]) for p in (pool[i] for i in test_idx)]
    y_test = [pool[i][3] for i in test_idx]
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
                               allow=ALLOWED, cpu_s=120)
    if run.ok:
        return run.result, None
    if run.timed_out:
        return None, ("runtime: wall timeout - the 120 s CPU limit plus slack "
                      "ran out; keep your period grid / per-curve work cheap")
    reason = "runtime: " + (run.error or f"child exit {run.returncode}")
    if run.returncode is not None and run.returncode < 0:
        reason = ("runtime: artifact process killed with no output - most likely "
                  "it exceeded the 120 s CPU or 2 GiB memory limit; keep the "
                  "grid coarse enough (a period grid of a few hundred trials "
                  "over ~2,500 curves is near the budget already)")
    return None, reason


def contract_ok(order, n):
    return (isinstance(order, list) and len(order) == n
            and all(isinstance(x, int) for x in order)
            and sorted(order) == list(range(n)))


# ---------------------------------------------------------------- feedback

def _stats(curve):
    t, m, e = curve
    n = len(m)
    mu = sum(m) / n
    sd = (sum((x - mu) ** 2 for x in m) / n) ** 0.5 or 1e-9
    z = [(x - mu) / sd for x in m]
    skew = sum(v ** 3 for v in z) / n
    kurt = sum(v ** 4 for v in z) / n
    lag = sorted(abs(m[i + 1] - m[i]) for i in range(n - 1))
    return [n, t[-1] - t[0], sd, skew, lag[len(lag) // 2], kurt]


def _profile(curves):
    n = len(curves)
    cols = [sum(s[j] for s in (_stats(c) for c in curves)) / n for j in range(6)]
    return "[" + " ".join(f"{c:9.4f}" for c in cols) + "]"


def structural_feedback(order, test, y_test, ap, floor):
    lines = [f"raw AP={ap:.6f}  pass bar={AP_PASS:.4f}  "
             f"prevalence floor={floor:.4f}"]
    if REFERENCE_AP is not None:
        lines[-1] += f"  reference={REFERENCE_AP:.4f}"
    base = []
    # NOTE (deliberate): skew is NOT in the naive-stat row. On this cadence
    # every epoch is near-random phase, so phase-curve moments ARE raw
    # sample moments - skew alone ranks at ~0.84 and would gift the loop
    # its first-order answer. The profile below still exposes it honestly.
    for name, k in (("std", 2), ("lag-mad", 4), ("kurt", 5)):
        vals = [_stats(c)[k] for c in test]
        for direction, sym in ((1, "^"), (-1, "v")):
            base.append(f"{name}{sym} "
                        f"{average_precision(sorted(range(len(test)), key=lambda i: direction * vals[i]), y_test):.3f}")
    lines.append("single naive stat AP: " + "  ".join(base))
    top = order[:50]
    tp = sum(1 for i in top if y_test[i] == 1)
    lines.append(f"top-50 returned: {tp} RRc / {50 - tp} RRab")
    rrc = [test[i] for i in range(len(test)) if y_test[i] == 1]
    rrab = [test[i] for i in range(len(test)) if y_test[i] == 0]
    lines.append("profiles [n_epochs span_d std_mag skew lag-mad kurt]:")
    fp = [test[i] for i in top if y_test[i] == 0]
    tpr = [test[i] for i in top if y_test[i] == 1]
    if fp:
        lines.append(f"  your first 10 FALSE:   {_profile(fp[:10])}")
    if tpr:
        lines.append(f"  your first 10 correct: {_profile(tpr[:10])}")
    lines.append(f"  RRc mean:     {_profile(rrc)}")
    lines.append(f"  RRab mean:    {_profile(rrab)}")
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
        print(f"contract: rank(train_curves, test_curves) must return a "
              f"permutation of 0..{len(test) - 1} (list of ints, each exactly "
              f"once, most-RRc-like first); got {type(order).__name__}"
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
