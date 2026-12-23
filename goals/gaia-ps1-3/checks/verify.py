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
  cpu cap   400 s (declared 2026-12-23 for NIGHT 2, pre-registration:
            gaia-ps1-1's cap-edge finding - the night-1 champion's true
            demand measured 330-355 s at a 600 s diagnostic and it died
            SIGXCPU 17/17 at the 300 s cap. A contract that admits no
            artifact the engine actually evolves cannot score one. 400 s
            admits boost60 (259-267 s, 33% headroom) AND night-1-class
            artifacts (13% headroom); cap economics are a ruler property;
            bar calibration stays valid because every calibration recipe
            fits both caps.)
  split     md5-mixed seeded shuffle (standing mechanism). Author split
            seed 20270303 PUBLIC (night-3 author split; night 1/2 splits
            20270301/20270302 are open public holdouts); referee families
            I,J minted 2026-12-23 SEALED: sha256 bc6311d5... committed
            pre-launch (FINDINGS), numbers disclosed + hash-verified at
            closeout. Night-1/2 families E,F,G,H are BURNED (graded).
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
SEED_SPLIT = 20270303   # author split (public); referee families I,J sealed

AP_PASS = 0.9894        # NIGHT BAR (set 2026-12-23, pre-launch): graded-
                        # split calibration q23 on 6 public seeds with cap-
                        # fitting hand recipes: logistic mean 0.9858
                        # sd 0.0018 (2 s); boost60 mean 0.9841 sd 0.0008
                        # (~265 s at the 300 s cap). BAR = best mean +
                        # 2*spread. Split noise is TINY here (36,520 test
                        # rows, ~16.5k positives) vs gaia-lpv-1's +-0.02 -
                        # the +2sd rule yields a tight, honest bar.
REFERENCE_AP = 0.5180   # reference/reference_ps1.py (max-band stdev sort)
                        # on the graded author split, measured 2026-12-23
                        # after the pool-order fix (identity artifact then
                        # scored 0.0000; random 0.0057; memorizer policy-
                        # zeroed)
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
        li = head.index(LABEL)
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
            pool.append((p[0], feat, int(p[li])))
    # ORDER DISCIPLINE (2026-12-23, honesty anchor caught it red-handed):
    # the harvest wrote positives first; an identity-sort artifact scored
    # 1.0 on the label-ordered test indices. Pool order MUST be content-
    # derived and label-independent: sort by source_id.
    pool.sort(key=lambda t: int(t[0]))
    return [[feat, lab] for _, feat, lab in pool]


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
    run = sandbox.run_artifact(rank_path, "rank", args=[train, test],
                               allow=ALLOWED, cpu_s=400, mem_mb=32768)
    if run.ok:
        return run.result, None
    if run.timed_out:
        return None, ("runtime: wall timeout - the 400 s CPU limit plus slack "
                      "ran out; ~36k training rows x 32 features is expensive "
                      "in pure python - subsample or go linear")
    reason = "runtime: " + (run.error or f"child exit {run.returncode}")
    if run.returncode is not None and run.returncode < 0:
        reason = ("runtime: artifact process killed with no output - most likely "
                  "it exceeded the 400 s CPU or 32 GiB memory limit; a deep "
                  "tree ensemble will not fit - keep models cheap")
    return None, reason


def contract_ok(order, n):
    return (isinstance(order, list) and len(order) == n
            and all(isinstance(x, int) for x in order)
            and sorted(order) == list(range(n)))


# ---------------------------------------------------------------- feedback

F_G = feature_names()
IDX = {name: F_G.index(name) for name in
       ("gmeanpsfmag", "gmeanpsfmagstd", "ymeanpsfmag", "ymeanpsfmagstd",
        "imeanpsfmagstd")}


def _stats(feats):
    return [feats[IDX["gmeanpsfmag"]], feats[IDX["gmeanpsfmagstd"]],
            feats[IDX["ymeanpsfmag"]], feats[IDX["ymeanpsfmagstd"]],
            feats[IDX["imeanpsfmagstd"]]]


def _profile(rows):
    n = len(rows)
    cols = [sum(_stats(r)[j] for r in rows) / n for j in range(5)]
    return "[" + " ".join(f"{c:9.3f}" for c in cols) + "]"


def structural_feedback(order, test, y_test, ap, floor):
    lines = [f"raw AP={ap:.6f}  pass bar={AP_PASS:.4f}  "
             f"prevalence floor={floor:.4f}"]
    if REFERENCE_AP:
        lines[-1] += f"  reference={REFERENCE_AP:.4f}"
    base = []
    for name in ("gmeanpsfmag", "gmeanpsfmagstd", "ymeanpsfmag",
                 "ymeanpsfmagstd", "imeanpsfmagstd"):
        j = IDX[name]
        vals = [t[j] for t in test]
        for direction, sym in ((1, "^"), (-1, "v")):
            base.append(
                f"{name.replace('meanpsfmag', ':')}{sym} "
                f"{average_precision(sorted(range(len(test)), key=lambda i: direction * vals[i]), y_test):.3f}")
    lines.append("single stat AP: " + "  ".join(base))
    top = order[:50]
    tp = sum(1 for i in top if y_test[i] == 1)
    lines.append(f"top-50 returned: {tp} LPV / {50 - tp} not-LPV")
    pos = [test[i] for i in range(len(test)) if y_test[i] == 1]
    neg = [test[i] for i in range(len(test)) if y_test[i] == 0]
    lines.append("profiles [g_mean g_std y_mean y_std i_std]:")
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
    rank = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else pathlib.Path("rank.py")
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
        print(f"policy: disallowed import(s): {', '.join(bad)}")
        print("SCORE: 0.00")
        return 1
    train, test, y_test = load_split()
    # FIX 2026-12-23 (night restart, after 5 dead asks): sandbox.run_artifact
    # runs its child in an EMPTY temp cwd - the artifact path MUST be
    # absolute or the child FileNotFoundError's every time.
    order, err = run_artifact(str(rank.resolve()), train, test)
    if err:
        print(err)
        print("SCORE: 0.00")
        return 1
    if not contract_ok(order, len(test)):
        print("contract: rank() must return a list of ints - a permutation "
              f"of range({len(test)})")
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
