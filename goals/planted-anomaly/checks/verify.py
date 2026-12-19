#!/usr/bin/env python3
"""Verifier for the planted-anomaly goal: hidden-split average precision on
real Gaia light curves.

Run by loop-kit with cwd = the branch workspace; grades ./rank.py only.
The graded data (data/gaia/series.csv, Gaia DR1 variable-candidate epoch
photometry) never passes through the workspace: verify.py reads it, cleans
it, applies the seeded curve split, PLANTS seeded synthetic anomalies into
half of the test curves (author seeds below; hidden from the artifact), and
hands the artifact the curves IN MEMORY via the loop-kit sandbox runner.

Task the artifact faces: rank the test light curves by "has a planted
transient" - flare, single transit dip, periodic eclipses, or step outburst -
against a background of REAL variable stars (semi-regular giants, rotators,
eclipsing binaries: the hard confusers real surveys fight).

Scoring:
  raw   = average precision (step formula) of the order rank() returns,
          against the hidden planted labels of the test half.
  SCORE = (raw - FLOOR) / (AP_PASS - FLOOR), clipped to [0, 1], where
          FLOOR = test planted prevalence (~0.5) and AP_PASS is the
          absolute pass bar (set after author probes + cold smoke; see
          constants).
  exit 0 iff raw >= AP_PASS.

Import policy is loop-kit's shipped seal (STARTER rule 6): sandbox.
check_imports + run_artifact. Calibration anchors: scripts/calibrate.py.
"""
import hashlib
import math
import os
import pathlib
import random
import sys

LOOP_KIT = os.environ.get("LOOP_KIT") or str(pathlib.Path(__file__).resolve().parents[4] / "loop-kit")
if LOOP_KIT not in sys.path:
    sys.path.insert(0, LOOP_KIT)
import sandbox  # noqa: E402  (loop-kit's shipped two-layer seal)

# ---------------------------------------------------------------- constants

GOAL_DIR = pathlib.Path(__file__).resolve().parent.parent
CSV_PATH = GOAL_DIR.parent.parent / "data" / "gaia" / "series.csv"

ALLOWED = sandbox.DEFAULT_ALLOW

SEED_SPLIT = 20261219      # curve split seed, documented in seed.md
SEED_PLANT = 20260119      # anomaly-planting seed (author-side, hidden)
MIN_EPOCHS = 25            # clean-epoch floor; shorter curves are dropped

# pass bar (raw AP): PLACEHOLDER until author probes + cold smoke measure
# the reachable band; final value documented below when set.
AP_PASS = 0.7000          # absolute pass bar (raw AP), documented in seed.md:
                          #   chosen so the hand reference normalizes to ~0.93
                          #   (goal-1's reference>=0.90 calibration rule);
                          #   naive single stats span 0.43-0.62, the reference
                          #   (train-calibrated excess range+skew) hits 0.6865.
REFERENCE_AP = 0.686496582587306  # raw AP of reference/reference_anomaly.py v3,
                          # measured 2026-12-18 through the full sandbox path
                          # with the md5-mixed seeds.

# planting mix and parameter ranges (author-side; documented in seed.md):
TYPE_WEIGHTS = [("flare", 30), ("transit", 20), ("eclipse", 25), ("step", 25)]

# ---------------------------------------------------------------- load+split

_split_cache = None


def load_curves():
    """Parse series.csv into clean curves, ordered by source_id ascending.

    Each curve: (source_id, times, mags, errs) with times in days since the
    curve's first epoch, mags Gaia G, errs the 1.0857*flux_err/flux mag
    errors. Drops rows rejected by the variability processing, non-positive
    fluxes, and curves left with < MIN_EPOCHS epochs.
    """
    per = {}
    with CSV_PATH.open() as f:
        for r in csv_iter(f):
            if r["rejected_by_variability_processing"].strip().lower() == "true":
                continue
            flux = float(r["g_flux"])
            ferr = float(r["g_flux_error"])
            if flux <= 0 or ferr <= 0:
                continue
            sid = r["source_id"]
            per.setdefault(sid, []).append(
                (float(r["observation_time"]), float(r["g_magnitude"]),
                 1.0857 * ferr / flux))
    curves = []
    for sid in sorted(per):
        pts = sorted(per[sid])
        if len(pts) >= MIN_EPOCHS:
            t0 = pts[0][0]
            curves.append((sid, [p[0] - t0 for p in pts],
                           [p[1] for p in pts], [p[2] for p in pts]))
    return curves


def csv_iter(f):
    import csv as _csv
    header = next(f).strip().split(",")
    for line in f:
        vals = line.rstrip("\n").split(",")
        if len(vals) == len(header):
            yield dict(zip(header, vals))


def load_split():
    """Deterministic seeded 50/50 curve split + seeded anomaly planting.

    Returns (train, test, y_test) where train/test are lists of curves
    [times, mags, errs] (no source_id - no leak) in stable order and
    y_test is 1 for planted curves.
    """
    global _split_cache
    if _split_cache is not None:
        return _split_cache
    curves = load_curves()
    # the split and planting seeds are author constants MIXED with the md5
    # of the data file: an artifact inside the sandbox (no file access)
    # cannot replay which curves got which anomaly even if it guesses the
    # seeds - the label oracle stays hidden by construction.
    mix = int(hashlib.md5(CSV_PATH.read_bytes()).hexdigest()[:12], 16)
    ids = list(range(len(curves)))
    rng = random.Random(SEED_SPLIT ^ mix)
    rng.shuffle(ids)
    half = len(ids) // 2
    train_idx = sorted(ids[:half])
    test_idx = sorted(ids[half:])
    train = [[list(c[1]), list(c[2]), list(c[3])] for c in
             (curves[i] for i in train_idx)]
    test = [[list(c[1]), list(c[2]), list(c[3])] for c in
            (curves[i] for i in test_idx)]

    prng = random.Random(SEED_PLANT ^ mix)
    order = list(range(len(test)))
    prng.shuffle(order)
    planted = set(order[:len(test) // 2])
    for i in sorted(planted):
        _plant_one(test[i], prng)
    y_test = [1 if i in planted else 0 for i in range(len(test))]
    _split_cache = (train, test, y_test)
    return _split_cache


def _plant_one(curve, rng):
    """Multiply the curve's fluxes by a seeded anomaly profile.

    curve is the artifact-visible [times, mags, errs] list; only mags
    (index 1) is modified.
    """
    times, mags = curve[0], curve[1]
    n = len(times)
    span = times[-1] - times[0]
    lo = times[0] + 0.10 * span
    hi = times[-1] - 0.10 * span
    total = sum(w for _, w in TYPE_WEIGHTS)
    pick = rng.randrange(total)
    kind = TYPE_WEIGHTS[0][0]
    acc = 0
    for name, w in TYPE_WEIGHTS:
        acc += w
        if pick < acc:
            kind = name
            break
    delta = [0.0] * n  # relative flux change, added to (1 + delta)
    if kind == "flare":
        t0 = rng.uniform(lo, hi)
        amp = rng.uniform(0.25, 1.0)          # fractional flux rise
        rise = rng.uniform(0.3, 1.5)
        tau = rng.uniform(1.0, 15.0)
        for j, t in enumerate(times):
            if t >= t0:
                shape = math.exp(-(t - t0) / tau)
                if t - t0 < rise:
                    shape *= (t - t0) / rise
                delta[j] = amp * shape
    elif kind == "transit":
        tc = rng.uniform(lo, hi)
        depth = rng.uniform(0.25, 0.6)        # fractional flux drop
        width = rng.uniform(0.4, 2.5)         # days, full box
        for j, t in enumerate(times):
            if abs(t - tc) <= width / 2:
                delta[j] = -depth
    elif kind == "eclipse":
        period = rng.uniform(2.0, 12.0)
        tc = rng.uniform(lo, hi)
        depth = rng.uniform(0.15, 0.45)
        width = rng.uniform(0.3, 1.6)
        k0 = int((times[0] - tc) / period) - 1
        for j, t in enumerate(times):
            k = round((t - tc) / period)
            if abs(t - (tc + k * period)) <= width / 2 and k >= k0:
                delta[j] = -depth
    else:  # step / outburst onset
        t0 = rng.uniform(lo, hi)
        amp = rng.uniform(0.10, 0.28)         # fractional flux rise
        for j, t in enumerate(times):
            if t >= t0:
                delta[j] = amp
    for j in range(n):
        flux = 10.0 ** (-0.4 * mags[j])
        factor = 1.0 + delta[j]
        if factor <= 1e-6:
            factor = 1e-6
        curve[1][j] = -2.5 * math.log10(flux * factor)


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
    """loop-kit sandbox: sealed child, JSON-safe args (curves are float lists)."""
    run = sandbox.run_artifact(rank_path, "rank", args=[train, test],
                               allow=ALLOWED, cpu_s=120)
    if run.ok:
        return run.result, None
    if run.timed_out:
        return None, ("runtime: wall timeout - the 120 s CPU limit plus slack "
                      "ran out; keep your pass over the curves cheap")
    reason = "runtime: " + (run.error or f"child exit {run.returncode}")
    if run.returncode is not None and run.returncode < 0:
        reason = ("runtime: artifact process killed with no output - most likely "
                  "it exceeded the 120 s CPU or 2 GiB memory limit; keep the "
                  "scan cheap (per-curve O(n log n) or better) and stay well "
                  "inside one run")
    return None, reason


def contract_ok(order, n):
    return (isinstance(order, list) and len(order) == n
            and all(isinstance(x, int) for x in order)
            and sorted(order) == list(range(n)))


# ---------------------------------------------------------------- feedback

def _stats(curve):
    t, m, e = curve
    n = len(m)
    med = sorted(m)[n // 2]
    devs = sorted(abs(x - med) for x in m)
    mad = devs[n // 2]
    err_med = sorted(e)[n // 2]
    maxz = max(abs(m[j] - med) / max(e[j], 1e-4) for j in range(n))
    return [n, t[-1] - t[0], mad, err_med, maxz]


def _profile(curves):
    n = len(curves)
    return "[" + " ".join(f"{sum(s[j] for s in (_stats(c) for c in curves)) / n:9.2f}"
                          for j in range(5)) + "]"


def structural_feedback(order, test, y_test, ap, floor):
    lines = [f"raw AP={ap:.6f}  pass bar={AP_PASS:.4f}  "
             f"prevalence floor={floor:.4f}"]
    if REFERENCE_AP is not None:
        lines[-1] += f"  reference={REFERENCE_AP:.4f}"
    base = []
    for name, fn in [
        ("max|z|", lambda c: max(abs(c[1][j] - sorted(c[1])[len(c[1]) // 2])
                                 / max(c[2][j], 1e-4) for j in range(len(c[1])))),
        ("mad", lambda c: sorted(abs(x - sorted(c[1])[len(c[1]) // 2])
                                 for x in c[1])[len(c[1]) // 2]),
        ("range", lambda c: max(c[1]) - min(c[1])),
        ("std", lambda c: (sum((x - sum(c[1]) / len(c[1])) ** 2
                               for x in c[1]) / len(c[1])) ** 0.5),
        ("skew", lambda c: (lambda mu, sd: sum((x - mu) ** 3 for x in c[1])
                            / len(c[1]) / sd ** 3)(
            sum(c[1]) / len(c[1]),
            max((sum((x - sum(c[1]) / len(c[1])) ** 2
                     for x in c[1]) / len(c[1])) ** 0.5, 1e-9))),
    ]:
        vals = [fn(c) for c in test]
        for direction in (1, -1):
            apv = average_precision(
                sorted(range(len(test)), key=lambda i: direction * vals[i]), y_test)
            base.append(f"{name}{'^' if direction > 0 else 'v'} {apv:.3f}")
        vals.sort()
    lines.append("single naive stat AP: " + "  ".join(base))
    top = order[:50]
    tp = sum(1 for i in top if y_test[i] == 1)
    lines.append(f"top-50 returned: {tp} planted / {50 - tp} clean")
    planted = [test[i] for i in range(len(test)) if y_test[i] == 1]
    clean = [test[i] for i in range(len(test)) if y_test[i] == 0]
    lines.append("profiles [n_epochs span_d mad_mag med_err max|z|]:")
    fp = [test[i] for i in top if y_test[i] == 0]
    tpr = [test[i] for i in top if y_test[i] == 1]
    if fp:
        lines.append(f"  your first 10 FALSE:  {_profile(fp[:10])}")
    if tpr:
        lines.append(f"  your first 10 planted: {_profile(tpr[:10])}")
    lines.append(f"  planted mean:   {_profile(planted)}")
    lines.append(f"  clean mean:     {_profile(clean)}")
    return lines


# ---------------------------------------------------------------- main

def main():
    rank = pathlib.Path("rank.py")
    if not rank.exists():
        print("contract: rank.py missing - reply with exactly one fenced block "
              "containing the whole file")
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
              f"once, most-anomalous-looking first); got {type(order).__name__}"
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
