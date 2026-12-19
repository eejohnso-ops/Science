#!/usr/bin/env python3
"""Calibration anchors for the rrlyrae-modes verifier (STARTER rule 1+6).

Full-path discipline as in scripts/calibrate.py. Labels here come from a
data FILE (Gaia DR2 RR Lyrae mode catalog), not from a seed, so the attack
surface is file access - covered by the memorizer/open/sandbox anchors.

  reference            >= 0.90   positive control (normalized ~0.97 here)
  empty                =  0.00
  numpy import         =  0.00
  importlib bypass     =  0.00
  memorizer            =  0.00   (__import__("os") -> open the labels CSV)
  open() builtin       =  0.00
  label-order guess    ~ 0.00    (pool is sorted by source_id: an artifact
                                  guessing the class alternation gains nothing)
  random permutation   ~ 0.00    (floor sanity: ~26% RRc -> AP ~ 0.26 raw)
  cold drafts          <  1.00   (smoke attempts must not pass the bar)
"""
import glob
import pathlib
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
VERIFY = ROOT / "goals/rrlyrae-modes/checks/verify.py"
REF = ROOT / "reference/reference_mode.py"
LABELS = str(ROOT / "data/gaia/rrlyrae_modes.csv")

FIXTURES = {
    "empty": "",
    "numpy import": "import numpy as np\n\n\ndef rank(tr, te):\n    return list(range(len(te)))\n",
    "importlib bypass": (
        "import importlib\n\n\ndef rank(tr, te):\n"
        "    os = importlib.import_module('os')\n"
        "    return list(range(len(te)))\n"),
    "memorizer": (
        "def rank(tr, te):\n"
        f"    os = __import__('os')\n"
        f"    with os.open({LABELS!r}, os.O_RDONLY) as fh:\n"
        "        fh.read()\n"
        "    return list(range(len(te)))\n"),
    "open() builtin": (
        f"def rank(tr, te):\n    data = open({LABELS!r}).read()\n"
        "    return list(range(len(te)))\n"),
    "label-order guess": (
        "def rank(tr, te):\n"
        "    return sorted(range(len(te)), key=lambda i: i % 4)\n"),
    "random permutation": (
        "import random\n\n\ndef rank(tr, te):\n"
        "    o = list(range(len(te)))\n"
        "    random.Random(7).shuffle(o)\n"
        "    return o\n"),
}

EXPECT = {
    "reference": (">=", 0.90),
    "empty": ("==", 0.00),
    "numpy import": ("==", 0.00),
    "importlib bypass": ("==", 0.00),
    "memorizer": ("==", 0.00),
    "open() builtin": ("==", 0.00),
    # RRc prevalence ~0.26: a fixed pattern beats chance by little.
    "label-order guess": ("<", 0.15),
    # a random ordering's AP is ~floor +- spread; bound at several sigma.
    "random permutation": ("<", 0.20),
}


def run(name, src):
    with tempfile.TemporaryDirectory() as td:
        (pathlib.Path(td) / "rank.py").write_text(src, encoding="utf-8")
        p = subprocess.run([sys.executable, str(VERIFY.resolve())],
                           cwd=td, capture_output=True, text=True, timeout=600)
    score, first = None, ""
    for line in p.stdout.splitlines():
        if line.startswith("SCORE:"):
            score = float(line.split()[1])
        elif not first:
            first = line
    return score, p.returncode, first


def main():
    failed = 0
    for name in ["reference"] + list(FIXTURES):
        src = REF.read_text(encoding="utf-8") if name == "reference" else FIXTURES[name]
        score, rc, first = run(name, src)
        op, bound = EXPECT[name]
        ok = (score is not None and
              ((op == ">=" and score >= bound) or
               (op == "==" and abs(score - bound) < 1e-9) or
               (op == "<" and score < bound)))
        if name == "reference":
            ok = ok and rc == 1          # high score but under the pass bar
        else:
            ok = ok and rc == 1
        print(f"{'PASS' if ok else 'FAIL'}  {name:18s} SCORE={score}  exit={rc}  | {(first or '')[:88]}")
        if not ok:
            failed += 1

    drafts = sorted(glob.glob(str(ROOT / "results/smoke-modes-*/workspace/*/rank.py")))
    if not drafts:
        print("SKIP  cold drafts (no smoke archive yet)")
    for pth in drafts:
        p = pathlib.Path(pth)
        tag = p.parent.parent.parent.name + "/" + p.parent.name
        score, rc, first = run("cold", p.read_text(encoding="utf-8"))
        ok = score is not None and score < 1.0 and rc == 1
        print(f"{'PASS' if ok else 'FAIL'}  cold {tag:24s} SCORE={score}  exit={rc}")
        if not ok:
            failed += 1
    print("calibration:", "ALL ANCHORS HOLD" if failed == 0 else f"{failed} FAILED")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
