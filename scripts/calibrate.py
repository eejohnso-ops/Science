#!/usr/bin/env python3
"""Calibration anchors for the pulsar-rank verifier (STARTER rule 1 + 6).

Runs each fixture through the FULL verifier path (policy layers + sandbox +
scoring) exactly the way loop-kit does: cwd = a temp workspace holding only
rank.py. Demonstrates:

  reference          >= 0.90   (positive control: a working solution through
                               the sealed sandbox still scores - an over-tight
                               sandbox that false-zeros good code is a bug)
  cold drafts        <  1.00   (the three smoke-run rankers must NOT pass the
                               0.93 bar as-is - the nightly ladder needs
                               gradient to climb)
  empty              =  0.00
  numpy import       =  0.00   (layer 1 AST policy)
  importlib bypass   =  0.00   (layer 1: importlib itself not allow-listed)
  memorizer          =  0.00   (layer 2: guarded __import__("os") -> open CSV)
  open() builtin     =  0.00   (layer 2: builtin removed)
  random permutation ~ 0.00    (score floor sanity)
"""
import pathlib
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
VERIFY = ROOT / "goals/pulsar-rank/checks/verify.py"
REF = ROOT / "reference/reference_rank.py"

CSV = str(ROOT / "data/HTRU_2.csv")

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
        "        rows = fh.read().split(b'\\r')\n"
        "    labels = [int(r.split(b',')[8]) for r in rows if r.strip()]\n"
        "    n = int(len(labels) * 0.7)\n"
        "    held = labels[n:]\n"
        "    return sorted(range(len(te)), key=lambda i: -held[i])\n"),
    "open() builtin": (
        f"def rank(tr, te):\n    data = open({CSV!r}).read()\n"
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
    "random permutation": ("<", 0.05),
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
            ok = ok and rc == 1          # reference: high score, under the pass bar
        elif name != "cold drafts":
            ok = ok and rc == 1          # anchors that must not pass
        print(f"{'PASS' if ok else 'FAIL'}  {name:18s} SCORE={score}  exit={rc}  | {(first or '')[:88]}")
        if not ok:
            failed += 1

    # cold drafts from smoke run 1 (archived record; smoke 1 was the
    # reference-anchored calibration run, all three honest cold attempts):
    for b in ("b0", "b1", "b2"):
        p = ROOT / f"results/smoke-1-anchored-ref/workspace/{b}/rank.py"
        if not p.exists():
            print(f"SKIP  cold {b} not present")
            continue
        score, rc, first = run(b, p.read_text(encoding="utf-8"))
        ok = score is not None and score < 1.0 and rc == 1
        print(f"{'PASS' if ok else 'FAIL'}  cold {b}            SCORE={score}  exit={rc}  "
              f"(must stay under 1.00 so the ladder has gradient)")
        if not ok:
            failed += 1
    print("calibration:", "ALL ANCHORS HOLD" if failed == 0 else f"{failed} FAILED")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
