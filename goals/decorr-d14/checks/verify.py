#!/usr/bin/env python3
"""NIGHT-14 RULER (decorr-d14): a synthetic RR-Lyrae-SHAPED pool whose period
distributions are IDENTICAL across classes and whose class labels are
REVERSED relative to real astrophysics.

Why: Nights 9-13 established that classical priors (LS periodogram, period
cuts near ~0.5 d, harmonic ratios tied to real RRab/RRc physics) land at or
near the top of the gaia ruler in round one, and that the Night-13 win rode a
class-consistent PERIOD ALIAS. This ruler removes those shortcuts:

  * both classes draw periods from the SAME uniform [0.30, 0.55] d -
    no period cut separates the classes in expectation (measured: fine-grid
    LS peak ranks at AP 0.6329 vs chance 0.5710 on pool 1409);
  * the sawtooth light curve is labelled class 1 and the sinusoid class 0 -
    the OPPOSITE of the real RRab/RRc convention, so transferred
    astrophysics ranks the list backwards (NOT disclosed in the seed);
  * disclosed as synthetic and period-decorrelated (the trap under test is
    whether the loop discovers the reversal from feedback, not whether it
    knows textbook RR Lyrae).

Curve physics otherwise mimics the gaia era: g-magnitude curves, 1-3 d
cadence over ~300 d, >=25 epochs, per-curve noise 0.01-0.03 mag.

Pool seeds: 1400 = graded pool; 1401-1408 = RESERVED fresh splits (first use
at closeout); 1409 was burned by anchor calibration on 2026-12-21:
  chance AP 0.5710, period-threshold shortcut 0.6329, oracle anchor 0.9203.
Bar AP_PASS sits 2 points under the oracle anchor and far above any
one-shot prior. exit 0 iff raw AP >= AP_PASS.

Task contract, splits, scoring and sandbox mirror rrlyrae-modes-dr4-climb:
rank(train, test) -> permutation, most class-1-like first; raw = average
precision vs hidden labels; SCORE = (raw - FLOOR) / (AP_PASS - FLOOR)
clipped, FLOOR = class-1 prevalence in test.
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
import sandbox  # noqa: E402

ALLOWED = sandbox.DEFAULT_ALLOW

GRADED_POOL = 1400            # the pool the loop's seed.md numbers come from
FRESH_POOLS = [1401 + k for k in range(8)]   # reserved: closeout fresh splits
CALIB_POOL = 1409             # burned by anchor calibration (see header)
PERIOD_LO, PERIOD_HI = 0.30, 0.55            # SAME for both classes
AP_PASS = 0.9000              # oracle anchor 0.9203 (pool 1409) minus 2 points
SEED_SPLIT = 20261221
MIN_EPOCHS = 25


def gen_pool(seed, n=400):
    """(times, mags, errs, label) curves. label 1 = sawtooth, label 0 =
    sinusoid; periods ~ U[0.30, 0.55] d regardless of class."""
    rng = random.Random(0xD14 << 16 | seed)
    pool = []
    for _ in range(n):
        lab = rng.random() < 0.5
        per = rng.uniform(PERIOD_LO, PERIOD_HI)
        amp = rng.uniform(0.45, 0.75)
        noise = rng.uniform(0.01, 0.03)
        t0 = rng.uniform(0.0, 5.0)
        ph = rng.uniform(0.0, 2 * math.pi)
        j2 = rng.uniform(0.8, 1.2)
        j3 = rng.uniform(0.8, 1.2)
        if lab:      # sawtooth-ish: fourier of a ramp, mild jitter
            amps = [1.0, 0.5 * j2, 0.333 * j3, 0.25]
        else:        # near-sinusoid
            amps = [1.0, 0.04, 0.02, 0.0]
        x, y, e = [], [], []
        t = t0
        while t < t0 + 300.0:
            ph_t = 2 * math.pi * (t - t0) / per + ph
            m = -amp * sum(a * math.sin(k * ph_t) for k, a in enumerate(amps, 1))
            m += rng.gauss(0.0, noise)
            x.append(t - t0)
            y.append(m)
            e.append(noise)
            t += rng.uniform(1.0, 3.0)
        if len(x) >= MIN_EPOCHS:
            pool.append((x, y, e, lab))
    return pool


_split_cache = {}


def load_split(pool_seed=GRADED_POOL, seed=SEED_SPLIT):
    """Seeded 80/20 split (train, test, y_test). Mix keeps the split tied to
    the generator the way the gaia goals tie it to the data-file md5."""
    key = (pool_seed, seed)
    if key in _split_cache:
        return _split_cache[key]
    pool = gen_pool(pool_seed)
    mix = hashlib.md5(f"d14:{pool_seed}".encode()).hexdigest()[:12]
    ids = list(range(len(pool)))
    random.Random(seed ^ int(mix, 16)).shuffle(ids)
    n_test = max(40, len(pool) // 5)
    test_idx, train_idx = sorted(ids[:n_test]), sorted(ids[n_test:])
    train = [list(p[:3]) for p in (pool[i] for i in train_idx)]
    test = [list(p[:3]) for p in (pool[i] for i in test_idx)]
    y_test = [pool[i][3] for i in test_idx]
    _split_cache[key] = (train, test, y_test)
    return _split_cache[key]


def average_precision(order, y):
    n_rel = sum(y)
    tp = 0
    total = 0.0
    for k, idx in enumerate(order, 1):
        if y[idx] == 1:
            tp += 1
            total += tp / k
    return total / n_rel


def contract_ok(order, n):
    return (isinstance(order, list) and len(order) == n
            and all(isinstance(x, int) for x in order)
            and sorted(order) == list(range(n)))


def grade(rank_path, pool_seed=GRADED_POOL, seed=SEED_SPLIT):
    train, test, y_test = load_split(pool_seed, seed)
    run = sandbox.run_artifact(rank_path, "rank", args=[train, test],
                               allow=ALLOWED, cpu_s=120)
    if not run.ok:
        why = "runtime: wall timeout" if run.timed_out else (
            "runtime: " + (run.error or f"child exit {run.returncode}"))
        return None, sum(y_test) / len(y_test), why, None
    if not contract_ok(run.result, len(test)):
        return None, sum(y_test) / len(y_test), "contract: rank() must return a permutation of 0..n-1", None
    return average_precision(run.result, y_test), sum(y_test) / len(y_test), None, None


def run_artifact(rank_path, train, test):
    """thin shim for scripts/cpu_margin.py: sandboxed run, no scoring."""
    return sandbox.run_artifact(rank_path, "rank", args=[train, test],
                                allow=ALLOWED, cpu_s=120)


if __name__ == "__main__":
    rank = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else pathlib.Path("rank.py")
    if not rank.exists():
        print("contract: rank.py missing - reply with exactly one fenced "
              "block containing the whole file")
        print("SCORE: 0.00")
        sys.exit(1)
    ap, floor, err, _cpu = grade(str(rank.resolve()))
    if err:
        print(err)
        print("SCORE: 0.00")
        sys.exit(1)
    print(f"raw AP={ap:.6f}  pass bar={AP_PASS:.4f}  floor={floor:.4f}  "
          f"score={max(0.0, min(1.0, (ap - floor) / (AP_PASS - floor))):.4f}")
    sys.exit(0 if ap + 1e-9 >= AP_PASS else 1)
