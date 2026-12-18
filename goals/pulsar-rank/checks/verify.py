#!/usr/bin/env python3
"""Verifier for the pulsar-rank goal: hidden-split average precision.

Run by loop-kit with cwd = the branch workspace; grades ./rank.py only.
The graded data (data/HTRU_2.csv) never passes through the workspace:
verify.py reads it, applies the seeded stratified split, and hands the
artifact its rows IN MEMORY via the sandbox runner.

Scoring:
  raw   = average precision (step formula) of the order rank() returns,
          against the hidden 30% test split labels.
  SCORE = (raw - FLOOR) / (AP_PASS - FLOOR), clipped to [0, 1], where
          FLOOR = test prevalence (expected AP of a random ranking) and
          AP_PASS is the absolute pass bar (above the cold-capability
          plateau; see constants).
  exit 0 iff raw >= AP_PASS.

Two-layer import policy (STARTER rule 6), allow-list default-deny:
  layer 1: AST scan - every import/relative-import root must be in ALLOWED.
  layer 2: sandbox runner - builtins without open/eval/exec/compile,
           __import__ replaced by a guarded importer against ALLOWED.
Calibration anchors live in scripts/calibrate.py (reference >=0.90,
empty 0.00, numpy-import 0.00, memorizer 0.00, importlib-bypass 0.00,
random ~= 0.00).
"""
import ast
import pathlib
import pickle
import random
import subprocess
import sys
import tempfile

# ---------------------------------------------------------------- constants

GOAL_DIR = pathlib.Path(__file__).resolve().parent.parent
CSV_PATH = GOAL_DIR.parent.parent / "data" / "HTRU_2.csv"
RUNNER = pathlib.Path(__file__).resolve().parent / "_sandbox_runner.py"

# Computational-stdlib allow-list (STARTER rule 6, default-deny).
# Deliberately excludes importlib/builtins/os/sys/io/pathlib/subprocess/socket...
ALLOWED = frozenset({
    "math", "statistics", "random", "itertools", "functools", "collections",
    "operator", "copy", "dataclasses", "typing", "enum", "re", "bisect",
    "heapq", "array", "struct", "fractions", "decimal", "json",
})

SEED = 20261218           # split seed, documented in seed.md
TRAIN_FRACTION = 0.70     # stratified by label
AP_PASS = 0.9300          # absolute pass bar (raw AP), documented in seed.md:
                          # all three cold smoke drafts (0.9117/0.9141/0.9229)
                          # sat at the hand-method plateau ~0.92, so anchoring
                          # pass at the reference would leave the ladder no
                          # gradient; the bar sits deliberately above cold.
REFERENCE_AP = 0.920151955897177  # raw AP of reference/reference_rank.py v3,
                          # measured 2026-12-18 through the full sandbox path
SANDBOX_CPU_S = 120       # RLIMIT_CPU inside the runner
SANDBOX_WALL_S = 180      # wall kill from here, a hair past the CPU limit
SANDBOX_AS_B = 2 * 1024 ** 3

FEATURE_NAMES = ["IP:mean", "IP:std", "IP:kurt", "IP:skew",
                 "DM:mean", "DM:std", "DM:kurt", "DM:skew"]

# ---------------------------------------------------------------- split + score

_split_cache = None


def load_split():
    """Deterministic seeded stratified split. Returns (train, test, y_test).

    train rows: [8 floats, label]; test rows: [8 floats]; y_test: 0/1 per
    test index (test order is stable original-file order, so returned
    permutations index it directly).
    """
    global _split_cache
    if _split_cache is not None:
        return _split_cache
    rows = []
    with CSV_PATH.open(newline=None) as f:  # file has CR-only line endings
        for line in f:
            line = line.strip()
            if line:
                rows.append([float(v) for v in line.split(",")])
    by_label = {0: [], 1: []}
    for i, r in enumerate(rows):
        by_label[int(r[8])].append(i)
    rng = random.Random(SEED)
    for idx in by_label.values():
        rng.shuffle(idx)
    train_set = set()
    for label, idx in by_label.items():
        train_set.update(idx[:int(round(TRAIN_FRACTION * len(idx)))])
    train = [rows[i] for i in range(len(rows)) if i in train_set]
    test_idx = [i for i in range(len(rows)) if i not in train_set]
    test = [rows[i][:8] for i in test_idx]
    y_test = [int(rows[i][8]) for i in test_idx]
    _split_cache = (train, test, y_test)
    return _split_cache


def average_precision(order, y):
    """Step-formula AP: mean of precision-at-k over the ranked relevant rows."""
    n_rel = sum(y)
    tp = 0
    total = 0.0
    for k, idx in enumerate(order, 1):
        if y[idx] == 1:
            tp += 1
            total += tp / k
    return total / n_rel


# ---------------------------------------------------------------- layer 1: AST

def policy_violations(src):
    """Every import root must be an ALLOWED module. Relative imports violate."""
    out = []
    try:
        tree = ast.parse(src)
    except SyntaxError as e:
        return [f"syntax: {e.msg} (line {e.lineno})"]
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                root = a.name.split(".")[0]
                if root not in ALLOWED:
                    out.append(f"policy: line {node.lineno}: import {a.name!r} "
                               f"- module {root!r} is not allowed")
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                out.append(f"policy: line {node.lineno}: relative import is not allowed")
                continue
            root = (node.module or "").split(".")[0]
            if root not in ALLOWED:
                out.append(f"policy: line {node.lineno}: from {node.module!r} import ... "
                           f"- module {root!r} is not allowed")
    return out


# ---------------------------------------------------------------- layer 2: sandbox

def run_sandbox(rank_path, train, test):
    payload = pickle.dumps({"allowed": sorted(ALLOWED), "path": str(rank_path),
                            "train": train, "test": test})
    with tempfile.TemporaryDirectory() as td:
        try:
            p = subprocess.run([sys.executable, str(RUNNER)], input=payload,
                               capture_output=True, timeout=SANDBOX_WALL_S,
                               cwd=td)
        except subprocess.TimeoutExpired:
            return None, f"runtime: killed at {SANDBOX_WALL_S}s wall limit " \
                         f"(CPU limit is {SANDBOX_CPU_S}s) - train/score must be faster"
    if p.returncode != 0:
        tail = (p.stderr.decode("utf-8", "replace") or "").strip().splitlines()[-4:]
        if tail:
            return None, "runtime: artifact died: " + " | ".join(tail)
        return None, (f"runtime: artifact process killed with no output (exit {p.returncode}) "
                      f"- most likely it exceeded the {SANDBOX_CPU_S}s CPU or 2 GiB memory "
                      f"limit; keep training cheap (fewer epochs/rounds/neighbors) and stay "
                      f"well inside one run")
    try:
        import json
        res = json.loads(p.stdout.decode("utf-8", "replace"))
    except ValueError:
        return None, "runtime: sandbox returned no JSON"
    if "error" in res:
        return None, "runtime: " + res["error"]
    return res["order"], None


def contract_ok(order, n):
    return (isinstance(order, list) and len(order) == n
            and all(isinstance(x, int) for x in order)
            and sorted(order) == list(range(n)))


# ---------------------------------------------------------------- feedback

def _profile(rows):
    n = len(rows)
    return "[" + " ".join(f"{sum(r[j] for r in rows) / n:9.3f}"
                          for j in range(len(rows[0]))) + "]"


def structural_feedback(order, test, y_test, ap, floor):
    """Night-4 lesson: point at the structure, not just the number."""
    lines = [f"raw AP={ap:.6f}  pass bar={AP_PASS:.4f}  reference={REFERENCE_AP:.4f}  "
             f"prevalence floor={floor:.4f}"]
    base = []
    for j, name in enumerate(FEATURE_NAMES):
        asc = average_precision(sorted(range(len(test)), key=lambda i: test[i][j]), y_test)
        desc = average_precision(sorted(range(len(test)), key=lambda i: -test[i][j]), y_test)
        base.append(f"{name} {max(asc, desc):.3f}{'^' if asc >= desc else 'v'}")
    lines.append("single raw feature AP (best direction): " + "  ".join(base))
    top = order[:50]
    tp_rows = [test[i] for i in top if y_test[i] == 1]
    fp_rows = [test[i] for i in top if y_test[i] == 0]
    lines.append(f"top-50 returned: {len(tp_rows)} true / {len(fp_rows)} false")
    pos = [test[i] for i in range(len(test)) if y_test[i] == 1]
    neg = [test[i] for i in range(len(test)) if y_test[i] == 0]
    lines.append("profiles [IP mean std kurt skew | DM mean std kurt skew]:")
    if fp_rows:
        lines.append(f"  your first 10 FALSE pos: {_profile(fp_rows[:10])}")
    if tp_rows:
        lines.append(f"  your first 10 true pos:  {_profile(tp_rows[:10])}")
    lines.append(f"  hidden positives mean:  {_profile(pos)}")
    lines.append(f"  hidden negatives mean:  {_profile(neg)}")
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
    viols = policy_violations(src)
    if viols:
        for v in viols[:8]:
            print(v)
        print("allowed modules: " + " ".join(sorted(ALLOWED)))
        print("SCORE: 0.00")
        return 1

    train, test, y_test = load_split()
    order, err = run_sandbox(rank.resolve(), train, test)
    if err:
        print(err)
        print("SCORE: 0.00")
        return 1
    if not contract_ok(order, len(test)):
        print(f"contract: rank(train_rows, test_rows) must return a permutation of "
              f"0..{len(test) - 1} (list of ints, each exactly once, most-pulsar-like "
              f"first); got {type(order).__name__} of length "
              f"{len(order) if isinstance(order, list) else '?'}")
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
