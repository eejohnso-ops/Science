#!/usr/bin/env python3
"""gaia-lpv-1 verifier: rank.py ranks Gaia DR3 vari_summary sources by
likelihood of being LONG-PERIOD VARIABLES (one-vs-rest).

Ruler instance pre-registered 2026-12-22 (FINDINGS GO block). Contract
cloned from goals/sdssq-16w/checks/verify.py with the data layer swapped:

  data      data/gaia_vari/ruler50k.tsv (ESAC async TAP, ORDER BY
            source_id, NO filter; md5-pinned in data/gaia_vari/MANIFEST -
            graded split derives from pinned bytes, loud guard on mismatch)
  label     in_vari_long_period_variable (the only family that cleared the
            headroom gate on unbiased data; results/gaia_vari/ladder_ruler50k.md)
  features  the 54 non-label numeric columns (18 variability stats x 3
            bands g_fov/bp/rp). in_vari_* columns NEVER cross; the model
            engineers everything else (sdssq precedent: the champion's
            wins came from engineered features, not given ones).
  artifact  rank.py defines rank(train, test): train = [(feature list,
            label 0/1)] (~25k rows), test = [feature list] (~25k rows);
            must return a permutation of range(len(test)), most-LPV-like
            first. Pure-python allow-list sandbox (loop-kit sandbox.py).
  cpu cap   240 s kept from sdssq for continuity - declared because BOTH
            sdssq champions operated at 95-100% of it (P37/P42 flags).
            25k training rows x 54 features is ~3x the sdssq load: deep
            boosting will NOT fit the cap; efficiency and engineering are
            the game (pre-registered P44 watches cap-kill pressure).
  split     md5-mixed seeded shuffle (sdssq mechanism). Author split seed
            20270129 public; referee families minted 2026-12-22, SEALED:
            sha256 of the seed file committed pre-launch, numbers
            disclosed and hash-verified at closeout.
  bar       AP_PASS: provenance in the constant. Hand ladder on the same
            slice (ladder split seed 20261222): random 0.0156 | logistic
            0.3071 | boost(60) 0.9212 | deep probe(150 trees, over cap)
            0.9290. Anatomy: residual is contaminant structure, NOT label
            noise (contradiction ~0.00) - unlike sdssq, the arc is open.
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

GOAL_DIR = pathlib.Path(__file__).resolve().parent.parent
DATA = GOAL_DIR.parent.parent / "data" / "gaia_vari" / "ruler50k.tsv"
MANIFEST = DATA.parent / "MANIFEST"

ALLOWED = sandbox.DEFAULT_ALLOW
LABEL = "in_vari_long_period_variable"
SEED_SPLIT = 20270129   # author split (public); referee families sealed separately

AP_PASS = 0.9400        # NIGHT GAIA-1 BAR (set 2026-12-22, pre-registration):
                        # deep probe 0.9290 (150 trees d6 - CANNOT fit the
                        # 240 s cap, upper reference on same features only)
                        # + 0.011 = the sdssq champion-over-hand-ladder delta
                        # (0.9916 vs 0.9808). Climb-pressure design: sits
                        # above every artifact measured by hand, inside the
                        # champion class's demonstrated reach.
REFERENCE_AP = 0.1811   # measured 2026-12-22: reference/reference_gaia.py
                        # (plain logistic, 54 stats, 12 epochs) graded through
                        # the FULL sandbox path on the author split (25k/25k,
                        # 348 test positives), artifact run 5.0 s. The hand
                        # ladder's logistic (0.307) used 2 extra color terms
                        # and more epochs on a different split - honest to
                        # quote the graded number here, the ladder number in
                        # FINDINGS.

# 54 contract features, file order: 18 stats per band (g_fov, bp, rp).
STATS = ("num_selected mean_obs_time time_duration min_mag max_mag mean_mag "
         "median_mag range_mag trimmed_range_mag std_dev_mag skewness_mag "
         "kurtosis_mag mad_mag abbe_mag iqr_mag stetson_mag "
         "std_dev_over_rms_err_mag outlier_median").split()
BANDS = ("g_fov", "bp", "rp")


def feature_names():
    return [f"{s}_{b}" for b in BANDS for s in STATS]


# ---------------------------------------------------------------- load+split

_split_cache = None


def load_pool():
    """(feats list, label) per source, ascending by source_id.

    Dash-runs/NULL -> 0.0 (the ladder convention, kept identical so hand
    reference numbers are comparable); a row whose numbers fail to parse is
    dropped. Every in_vari_* column is a label, never a feature.
    """
    raw = DATA.read_text(encoding="utf-8", errors="replace").splitlines()
    lines = [l for l in raw if "\t" in l]
    head = lines[0].split("\t")
    label_i = head.index(LABEL)
    sid_i = head.index("source_id")
    fcols = [i for i, h in enumerate(head)
             if not h.startswith("in_vari_") and h not in ("source_id", "solution_id")]
    rows = []
    for l in lines[1:]:
        c = l.split("\t")
        if len(c) != len(head):
            continue
        try:
            sid = int(c[sid_i])          # ESAC preamble separator lines are tabbed
            feats = [0.0 if (v in ("", "\\N", "NULL") or set(v) <= {"-"}) else float(v)
                     for v in (c[i] for i in fcols)]   # and dash-filled: not sources
        except ValueError:
            continue
        rows.append((sid, feats, 1 if c[label_i] == "true" else 0))
    by_id = {}
    for sid, feats, y in rows:          # Gaia source_id is primary: dupes impossible,
        by_id.setdefault(sid, (feats, y))   # but keep the guard honest
    pool = [by_id[k] for k in sorted(by_id)]
    return pool


def file_md5_mix():
    """Guard + split mix, sdssq-style: the graded split derives from the
    MANIFEST-pinned bytes; a changed file silently changes the split and
    every number ever quoted from this verifier."""
    h = hashlib.md5()
    with DATA.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    actual = h.hexdigest()
    pinned = None
    for line in MANIFEST.read_text(encoding="utf-8").splitlines():
        if line.startswith("ruler50k.tsv") or "md5=" in line and "ruler50k" in line:
            for tok in line.split():
                if tok.startswith("md5="):
                    pinned = tok[4:]
        if pinned:
            break
    if pinned and pinned != actual:
        raise SystemExit(
            f"verifier refuses to grade: {DATA.name} md5 {actual} != MANIFEST-pinned "
            f"{pinned}.\nGrading now would silently use a DIFFERENT split.\nRefetch"
            " from ESAC (MANIFEST records the exact query) or re-pin deliberately.")
    return int(actual[:8], 16)


def load_split(seed=None):
    """Seeded md5-mixed 50/50 shuffle split. seed=None -> author split.
    Referee closeout scripts call this with the sealed family seeds."""
    global _split_cache
    if seed is not None:
        return _split_for(seed)
    if _split_cache is not None:
        return _split_cache
    _split_cache = _split_for(SEED_SPLIT)
    return _split_cache


def _split_for(seed):
    pool = load_pool()
    ids = list(range(len(pool)))
    rng = random.Random(seed ^ file_md5_mix())
    rng.shuffle(ids)
    half = len(ids) // 2
    train_idx, test_idx = sorted(ids[:half]), sorted(ids[half:])
    train = [[pool[i][0], pool[i][1]] for i in train_idx]
    test = [pool[i][0] for i in test_idx]
    y_test = [pool[i][1] for i in test_idx]
    return train, test, y_test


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
                      "ran out; ~25k training objects x 54 stats is expensive "
                      "in pure python - subsample or go linear")
    reason = "runtime: " + (run.error or f"child exit {run.returncode}")
    if run.returncode is not None and run.returncode < 0:
        reason = ("runtime: artifact process killed with no output - most likely "
                  "it exceeded the 240 s CPU or 32 GiB memory limit; a deep "
                  "tree ensemble will not fit - keep models cheap")
    return None, reason


def contract_ok(order, n):
    return (isinstance(order, list) and len(order) == n
            and all(isinstance(x, int) for x in order)
            and sorted(order) == list(range(n)))


# ---------------------------------------------------------------- feedback

F_G = feature_names()
IDX = {name: F_G.index(name) for name in
       ("mean_mag_g_fov", "range_mag_g_fov", "stetson_mag_g_fov",
        "std_dev_over_rms_err_mag_g_fov", "kurtosis_mag_g_fov")}


def _stats(feats):
    return [feats[IDX["mean_mag_g_fov"]], feats[IDX["range_mag_g_fov"]],
            feats[IDX["stetson_mag_g_fov"]],
            feats[IDX["std_dev_over_rms_err_mag_g_fov"]],
            feats[IDX["kurtosis_mag_g_fov"]]]


def _profile(rows):
    n = len(rows)
    cols = [sum(_stats(r)[j] for r in rows) / n for j in range(5)]
    return "[" + " ".join(f"{c:9.3f}" for c in cols) + "]"


def structural_feedback(order, test, y_test, ap, floor):
    lines = [f"raw AP={ap:.6f}  pass bar={AP_PASS:.4f}  "
             f"prevalence floor={floor:.4f}"]
    if REFERENCE_AP is not None:
        lines[-1] += f"  reference={REFERENCE_AP:.4f}"
    base = []
    for name in ("mean_mag_g_fov", "range_mag_g_fov", "stetson_mag_g_fov",
                 "std_dev_over_rms_err_mag_g_fov"):
        j = IDX[name]
        vals = [t[j] for t in test]
        for direction, sym in ((1, "^"), (-1, "v")):
            base.append(
                f"{name.split('_mag')[0]}{sym} "
                f"{average_precision(sorted(range(len(test)), key=lambda i: direction * vals[i]), y_test):.3f}")
    lines.append("single stat AP: " + "  ".join(base))
    top = order[:50]
    tp = sum(1 for i in top if y_test[i] == 1)
    lines.append(f"top-50 returned: {tp} LPV / {50 - tp} not-LPV")
    pos = [test[i] for i in range(len(test)) if y_test[i] == 1]
    neg = [test[i] for i in range(len(test)) if y_test[i] == 0]
    lines.append("profiles [mean_g range_g stetson_g std_over_rms kurtosis]:")
    fp = [test[i] for i in top if y_test[i] == 0]
    tpr = [test[i] for i in top if y_test[i] == 1]
    if fp:
        lines.append(f"  your first 10 FALSE:   {_profile(fp[:10])}")
    if tpr:
        lines.append(f"  your first 10 correct: {_profile(tpr[:10])}")
    lines.append(f"  LPV mean:     {_profile(pos)}")
    lines.append(f"  not-LPV mean: {_profile(neg)}")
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
        print(f"contract: rank(train_rows, test_rows) must return a "
              f"permutation of 0..{len(test) - 1} (list of ints, each exactly "
              f"once, most-LPV-like first); got {type(order).__name__}"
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
