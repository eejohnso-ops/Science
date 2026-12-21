#!/usr/bin/env python3
"""NIGHT-15 RULER (decorr-d15): synthetic RR-shaped pool, HARD BY SIGNAL
OVERLAP (correction 25 design rules): same period-decorrelated, label-reversed
construction as d14, but difficulty set by overlapping class distributions and
deceptive formal errors, with ALL anchors calibrated on a period grid matched
to the baseline (500 steps over [0.29,0.57] ~ resolution 0.00056 d).

What makes it hard at full grid resolution (calibrated on burned pool 1509):
  * per-curve true noise sigma ~ U[0.02,0.05] mag, but the formal errs
    presented are sigma x U[1.0,1.6] - they OVERSTATE the noise, so
    error-based noise corrections systematically over-correct;
  * the harmonic-rich class has per-curve harmonic jitter U[0.4,1.3] on
    h2 and h3 - its low tail overlaps the sinusoid class (whose own h2/h3
    are U[0.04,0.10]/U[0.02,0.06] of amp): genuine distribution overlap;
  * anchors on 1509 (fine grid): naive uncorrected harmonic-ratio 0.8660,
    residual-noise-corrected 0.8815, true-noise oracle 0.9049. Bar 0.9000
    sits at the oracle minus epsilon: reachable only by inferring the
    real sigma from residuals and correcting the harmonic powers.
  * label reversal (sawtooth=class 1) retained undisclosed; period
    distributions identical (period shortcut measured on 1509 to follow).

Pool seeds: 1500 graded; 1501-1508 RESERVED (artifact first use only at
closeout); 1509 burned by calibration. exit 0 iff raw AP >= AP_PASS.

Task contract, splits, scoring, sandbox and the SCORE: feedback line mirror
rrlyrae-modes-dr4-climb exactly (persist parses "SCORE: x.xxxx").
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

GRADED_POOL = 1500            # the pool the loop's seed.md numbers come from
FRESH_POOLS = [1501 + k for k in range(8)]   # reserved: closeout fresh splits
CALIB_POOL = 1509             # burned by anchor calibration (see header)
PERIOD_LO, PERIOD_HI = 0.30, 0.55            # SAME for both classes
AP_PASS = 0.9000              # true-noise oracle 0.9049 on 1509, minus epsilon
SEED_SPLIT = 20261221
MIN_EPOCHS = 25


def gen_pool(seed, n=400):
    """(times, mags, errs, label) curves. label 1 = harmonic-rich (sawtooth
    family, per-curve jitter U[0.4,1.3] on h2/h3), label 0 = near-sinusoid
    (h2 U[0.04,0.10], h3 U[0.02,0.06]); periods ~ U[0.30,0.55] d for BOTH;
    true noise sigma ~ U[0.02,0.05], presented errs = sigma x U[1.0,1.6]
    (the errors LIE - they overstate sigma)."""
    rng = random.Random(0xD15 << 16 | seed)
    pool = []
    for _ in range(n):
        lab = rng.random() < 0.5
        per = rng.uniform(PERIOD_LO, PERIOD_HI)
        amp = rng.uniform(0.35, 0.75)
        sigma = rng.uniform(0.02, 0.05)
        err = sigma * rng.uniform(1.0, 1.6)
        t0 = rng.uniform(0.0, 5.0)
        ph = rng.uniform(0.0, 2 * math.pi)
        j2 = rng.uniform(0.4, 1.3)
        j3 = rng.uniform(0.4, 1.3)
        if lab:      # harmonic-rich, jittered into overlap with the sinusoids
            amps = [1.0, 0.5 * j2, 0.333 * j3, 0.25]
        else:        # near-sinusoid with its own small harmonics
            amps = [1.0, rng.uniform(0.04, 0.10), rng.uniform(0.02, 0.06), 0.0]
        x, y, e = [], [], []
        t = t0
        while t < t0 + 300.0:
            ph_t = 2 * math.pi * (t - t0) / per + ph
            m = -amp * sum(a * math.sin(k * ph_t) for k, a in enumerate(amps, 1))
            m += rng.gauss(0.0, sigma)
            x.append(t - t0)
            y.append(m)
            e.append(err)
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
    print(f"raw AP={ap:.6f}  pass bar={AP_PASS:.4f}  floor={floor:.4f}")
    print(f"SCORE: {max(0.0, min(1.0, (ap - floor) / (AP_PASS - floor))):.4f}")
    sys.exit(0 if ap + 1e-9 >= AP_PASS else 1)
