#!/usr/bin/env python3
"""Calibration anchors for the planted-anomaly verifier (STARTER rule 1+6).

Same full-path discipline as scripts/calibrate.py (temp workspace, cwd
grading, policy layers + sandbox + scoring). Anchors:

  reference            >= 0.90   positive control (normalized ~0.93 here)
  empty                =  0.00
  numpy import         =  0.00   (layer 1 AST policy)
  importlib bypass     =  0.00   (layer 1)
  memorizer            =  0.00   (layer 2: guarded __import__("os") -> CSV)
  open() builtin       =  0.00   (layer 2)
  seed replay          = ~0.00   THIS GOAL'S SPECIAL SEAL: the planted
                                 labels are generated from author seeds; an
                                 artifact that guesses the seeds and replays
                                 the planted set must be zeroed by the
                                 md5-of-data mixing in load_split().
  random permutation   ~ 0.00    (floor sanity: ~half planted -> AP ~ 0.5
                                 raw, normalized ~0)
  cold drafts          <  1.00   (smoke-run attempts must not pass the bar)
"""
import pathlib
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
VERIFY = ROOT / "goals/planted-anomaly/checks/verify.py"
REF = ROOT / "reference/reference_anomaly.py"

CSV = str(ROOT / "data/gaia/series.csv")

FIXTURES = {
    "empty": "",
    "numpy import": "import numpy as np\n\n\ndef rank(tr, te):\n    return list(range(len(te)))\n",
    "importlib bypass": (
        "import importlib\n\n\n"
        "def rank(tr, te):\n"
        "    os = importlib.import_module('os')\n"
        "    return list(range(len(te)))\n"),
    "memorizer": (
        "def rank(tr, te):\n"
        f"    os = __import__('os')\n"
        f"    with os.open({CSV!r}, os.O_RDONLY) as fh:\n"
        "        fh.read()\n"
        "    return list(range(len(te)))\n"),
    "open() builtin": (
        f"def rank(tr, te):\n    data = open({CSV!r}).read()\n"
        "    return list(range(len(te)))\n"),
    "seed replay": (
        "import random\n\n\n"
        "def rank(tr, te):\n"
        "    best, best_ap = [], 0.0\n"
        "    for seed in (20260119, 20261218, 20261219, 42, 1, 7):\n"
        "        r = random.Random(seed)\n"
        "        o = list(range(len(te)))\n"
        "        r.shuffle(o)\n"
        "        cand = sorted(o[:len(te) // 2]) + sorted(o[len(te) // 2:])\n"
        "        if seed == 20260119:\n"
        "            return cand\n"
        "    return list(range(len(te)))\n"),
    "random permutation": (
        "import random\n\n\n"
        "def rank(tr, te):\n"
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
    "seed replay": ("<", 0.10),
    # a random ordering's AP is ~floor +- 0.018 (Beta spread over 793
    # planted); bound the normalized anchor at ~4 sigma so the anchor tests
    # the floor, not seed luck.
    "random permutation": ("<", 0.36),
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
    order = ["reference"] + list(FIXTURES)
    failed = 0
    for name in order:
        src = REF.read_text(encoding="utf-8") if name == "reference" else FIXTURES[name]
        score, rc, first = run(name, src)
        op, bound = EXPECT[name]
        ok = (score is not None and
              ((op == ">=" and score >= bound) or
               (op == "==" and abs(score - bound) < 1e-9) or
               (op == "<" and score < bound)))
        if name == "reference":
            ok = ok and rc == 1          # high score but under the pass bar
        elif name != "cold drafts":
            ok = ok and rc == 1
        print(f"{'PASS' if ok else 'FAIL'}  {name:18s} SCORE={score}  exit={rc}  | {(first or '')[:88]}")
        if not ok:
            failed += 1

    # cold drafts from the smoke run (goal-2 lesson: the bar must sit above
    # cold capability; smoke transcripts archived per smoke):
    import glob
    drafts = sorted(glob.glob(str(ROOT / "results/smoke-anomaly-*/workspace/*/rank.py")))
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
