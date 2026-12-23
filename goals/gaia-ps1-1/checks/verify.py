#!/usr/bin/env python3
"""gaia-ps1-1 verifier: rank.py ranks Gaia LPV-catalog sources by likelihood
of being a LONG-PERIOD VARIABLE, scored on CROSS-SURVEY features: PS1 DR2
mean-stack light statistics only. Labels and features come from DIFFERENT
instruments and pipelines - the pattern both closed rulers demand.

Ruler instance pre-registered 2026-12-23 (FINDINGS GAIA-PS1 blocks).
Cloned from goals/gaia-lpv-1/checks/verify.py with the data layer swapped:

  data      data/gaia_ps1/ruler80k.tsv (MAST vo-tap harvest; md5-pinned in
            data/gaia_ps1/MANIFEST - graded split derives from pinned
            bytes, loud guard on mismatch)
  label     Gaia LPV membership (ruler80k column 'label')
  features  the 32 numeric PS1 mean-stack columns (mean, err, stdev, min,
            max, npt per g,r,i,z,y + nstackdetections + ndetections).
            ELIGIBILITY: all 32 columns complete by construction - the
            slice was harvested that way because PS1 MISSINGNESS alone
            predicts the label at AP ~0.93-0.99 (detectability shortcut,
            FINDINGS 2026-12-23); graded sources are ones where the
            contract is satisfiable, so no goal-terminal NaN values exist.
            source_id / psstak_oid / any positional column NEVER cross.
  artifact  rank.py defines rank(train, test): train = [(featlist, label)]
            (~36.5k rows offered; subsample as you like), test = [featlist]
            (~36.5k); must return a permutation of range(len(test)),
            most-LPV-like first. Pure-python allow-list sandbox.
  cpu cap   240 s (continuity with sdssq/gaia-lpv-1; cap economics are a
            ruler property - declare measured fit walls).
  split     md5-mixed seeded shuffle (standing mechanism). Author split
            seed 20270301 PUBLIC; referee families E,F minted 2026-12-23
            SEALED: sha256 bbbc8d24... committed pre-launch (FINDINGS),
            numbers disclosed + hash-verified at closeout.
  bar       AP_PASS: graded-split reference mean + 2*sd (the gaia-lpv-1
            calibration lesson), over public calibration seeds
            20270310-20270314 with CAP-FITTING hand recipes only.
            Numbers in results/gaia_ps1/barcal.md (q23).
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
DATA = GOAL_DIR.parent.parent / "data" / "gaia_ps1" / "ruler80k.tsv"
MANIFEST = DATA.parent / "MANIFEST"

ALLOWED = sandbox.DEFAULT_ALLOW
LABEL = "label"
SEED_SPLIT = 20270301   # author split (public); referee families E,F sealed

AP_PASS = 0.0000        # NIGHT BAR - filled by q23 calibration (reference
                        # mean + 2*sd on graded split, cap-fitting recipes)
                        # before launch; verifier refuses to run while it
                        # is still 0 (see main()).
REFERENCE_AP = None     # set at calibration time: author-split reference

_split_cache = None


def feature_names():
    with open(DATA) as f:
        head = f.readline().rstrip("\n").split("\t")
    return [h for h in head if h not in ("source_id", LABEL, "psstak_oid")]


def file_md5_mix():
    h = hashlib.md5()
    with open(DATA, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    actual = h.hexdigest()
    want = None
    if MANIFEST.exists():
        for line in MANIFEST.read_text().splitlines():
            if line.startswith("ruler80k.tsv") or "md5=" in line and "ruler80k" in line:
                for tok in line.split():
                    if tok.startswith("md5="):
                        want = tok[4:]
        if want is None:
            raise SystemExit("MANIFEST lacks the md5= token for ruler80k.tsv")
        if actual != want:
            raise SystemExit(
                f"verifier refuses to grade: {DATA.name} md5 {actual} != MANIFEST-pinned "
                f"{want} - graded data must match the pre-registered bytes")
    return int(actual[:15], 16)


def load_pool():
    names = feature_names()
    fi = []
    pool = []
    with open(DATA) as f:
        head = f.readline().rstrip("\n").split("\t")
        for h in names:
            fi.append(head.index(h))
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) != len(head):
                continue
            feat = []
            bad = False
            for j in fi:
                v = p[j].strip()
                if v in ("", "-999", "-999.0", "NULL", "null", "NaN"):
                    bad = True      # eligibility = contract satisfiable
                    break
                feat.append(float(v))
            if bad:
                continue
            pool.append((feat, int(p[head.index(LABEL)])))
    return pool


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
    return total / n_rel if n_rel else 0.0


def run_artifact(rank_path, train, test):
    import importlib.util
    spec = importlib.util.spec_from_file_location("rank_mod", rank_path)
    mod = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(mod)
    except Exception as e:
        return None, f"import error: {e}"
    if not hasattr(mod, "rank"):
        return None, "no rank(train, test) function defined"
    try:
        order = mod.rank([list(t) for t in train], [list(t) for t in test])
    except Exception as e:
        return None, f"runtime error: {e}"
    return order, None


def contract_ok(order, n):
    return (isinstance(order, (list, tuple)) and len(order) == n
            and sorted(order) == list(range(n)))


def main():
    if AP_PASS <= 0:
        raise SystemExit("AP_PASS unset (0) - bar calibration missing; "
                         "verifier refuses to grade")
    rank_path = sys.argv[1] if len(sys.argv) > 1 else "rank.py"
    train, test, y = load_split()
    order, err = run_artifact(rank_path, train, test)
    if err:
        print(f"FAIL {err}")
        return 1
    if not contract_ok(order, len(test)):
        print("FAIL contract: rank() must return a permutation of "
              f"range({len(test)})")
        return 1
    ap = average_precision(order, y)
    lines = [f"ap {ap:.6f}", f"bar {AP_PASS:.4f}",
             "PASS" if ap >= AP_PASS else "MISS"]
    if REFERENCE_AP is not None:
        lines[-1] += f"  reference={REFERENCE_AP:.4f}"
    print("  ".join(lines))
    return 0 if ap >= AP_PASS else 1


if __name__ == "__main__":
    sandbox.run_guarded(main, ALLOWED, wall_s=240, cpu_s=240, mem_mb=4096)
