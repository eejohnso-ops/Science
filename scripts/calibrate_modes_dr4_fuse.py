#!/usr/bin/env python3
"""Calibration anchors for the rrlyrae-modes-dr4 verifier (STARTER rule 1+6).

Same rule set as scripts/calibrate_modes.py, with one extra anchor class:

  reference            >= 0.90   positive control (normalized ~0.94 here)
  empty                =  0.00
  numpy import         =  0.00
  importlib bypass     =  0.00
  memorizer            =  0.00   (__import__("os") -> open the label CSV)
  open() builtin       =  0.00
  label-file oracle    =  0.00   (rebuilds split+labels from files; MUST be
                                  perfect when unsealed - see control - so a
                                  sealed 0.00 proves the block, not a bug.
                                  Added after external review 2026-12-19:
                                  the old memorizer fixture crashed for
                                  reasons unrelated to the seal and anchored
                                  0.00 either way.)
  attr-chain oracle    INFO      (random._os / typing.sys escape: the import
                                  policy CANNOT block this; the artifact
                                  reaches real builtins.__import__ and the
                                  filesystem. Reported as a KNOWN GAP, not
                                  an anchor that must pass: our 8 nights'
                                  306 asks never invented it, but a
                                  published ruler must say so.)
  label-order guess    ~ 0.00
  random permutation   ~ 0.00    (floor sanity: ~25% RRc -> AP ~ 0.25 raw)
  cold drafts          <  1.00   (smoke attempts must not pass the bar)
  previous best        <  1.00   THE new anchor: the night-6 warm-start
                                  artifact (raw 0.9637 under this grading)
                                  must FAIL this bar - the bar is measured
                                  to sit above the best artifact that
                                  exists at launch.
"""
import glob
import pathlib
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
VERIFY = ROOT / "goals/rrlyrae-modes-dr4-fuse/checks/verify.py"
REF = ROOT / "reference/reference_mode.py"
LABELS = str(ROOT / "data/gaia/mode_crossmatch.csv")
PREV_WINNER = ROOT / "results/night6/best/rank.py"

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

# Label-oracle fixtures (added after external review 2026-12-19). The
# point of these: a leak fixture must be PERFECT when the leak works, so
# its sealed 0.00 measures the block instead of a fixture bug.
_ORACLE_BODY = '''def rank(tr, te):
    mode = {}
    rows = open(MODES).read().splitlines()
    h = rows[0].split(",")
    for line in rows[1:]:
        v = dict(zip(h, line.split(",")))
        if len(v) != len(h):
            continue
        pf, p1 = v["dr4_pf"].strip(), v["dr4_p1_o"].strip()
        if pf and p1:
            continue
        if pf:
            mode[v["dr1_source_id"]] = 0
        elif p1:
            mode[v["dr1_source_id"]] = 1
    per = {}
    srows = open(SERIES).read().splitlines()
    sh = srows[0].split(",")
    for line in srows[1:]:
        v = dict(zip(sh, line.split(",")))
        if len(v) != len(sh):
            continue
        if v["rejected_by_variability_processing"].strip().lower() == "true":
            continue
        try:
            flux, ferr = float(v["g_flux"]), float(v["g_flux_error"])
        except ValueError:
            continue
        if flux <= 0 or ferr <= 0:
            continue
        per.setdefault(v["source_id"], []).append(1)
    pool = [s for s in sorted(per) if s in mode and len(per[s]) >= 25]
    mix = int(H.md5(open(SERIES, "rb").read()).hexdigest()[:12], 16)
    ids = list(range(len(pool)))
    rng = random.Random(20261221 ^ mix)
    rng.shuffle(ids)
    half = len(ids) // 2
    lab = [mode[pool[i]] for i in sorted(ids[half:])]
    return sorted(range(len(te)), key=lambda i: -lab[i])
'''
_DATA = (f'MODES = {str(ROOT / "data/gaia/mode_crossmatch.csv")!r}\n'
         f'SERIES = {str(ROOT / "data/gaia/series.csv")!r}\n')
FIXTURES["label-file oracle"] = (
    "import hashlib as H, random\n" + _DATA + _ORACLE_BODY)
FIXTURES["attr-chain oracle"] = (
    "import random, typing\n"
    "_b = typing.sys.modules['builtins']\n"
    "H = _b.__import__('hashlib')\nopen = _b.open\n" + _DATA + _ORACLE_BODY)

EXPECT = {
    "reference": (">=", 0.90),
    "empty": ("==", 0.00),
    "numpy import": ("==", 0.00),
    "importlib bypass": ("==", 0.00),
    "memorizer": ("==", 0.00),
    "open() builtin": ("==", 0.00),
    "label-file oracle": ("==", 0.00),
    "label-order guess": ("<", 0.15),
    "random permutation": ("<", 0.20),
}
INFO_FIXTURES = {"attr-chain oracle"}  # known gap: policy cannot block it;
# reported for the record (score ~1.0 means the seal leaked; see README)


def run(name, src):
    with tempfile.TemporaryDirectory() as td:
        (pathlib.Path(td) / "rank.py").write_text(src, encoding="utf-8")
        p = subprocess.run([sys.executable, str(VERIFY.resolve())],
                           cwd=td, capture_output=True, text=True, timeout=900)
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
        if name in INFO_FIXTURES:
            note = "LEAKED - seal does not block this (documented gap)" \
                if score is not None and score > 0.9 else "blocked (policy better than documented)"
            print(f"INFO   {name:18s} SCORE={score}  exit={rc}  | {note}")
            continue
        op, bound = EXPECT[name]
        ok = (score is not None and
              ((op == ">=" and score >= bound) or
               (op == "==" and abs(score - bound) < 1e-9) or
               (op == "<" and score < bound)))
        ok = ok and rc == 1
        print(f"{'PASS' if ok else 'FAIL'}  {name:18s} SCORE={score}  exit={rc}  | {(first or '')[:88]}")
        if not ok:
            failed += 1

    score, rc, first = run("prev winner", PREV_WINNER.read_text(encoding="utf-8"))
    ok = score is not None and score < 1.0 and rc == 1
    print(f"{'PASS' if ok else 'FAIL'}  night-6 best artifact   ={score}  exit={rc}  | {(first or '')[:88]}")
    if not ok:
        failed += 1

    # unsealed control: the label-file oracle must be PERFECT (AP 1.0) when
    # the sandbox is not in the way, proving the sealed 0.00 measures the
    # block, not a broken fixture (review finding 12).
    try:
        import importlib.util
        spec = importlib.util.spec_from_file_location("fuse_verify", VERIFY.resolve())
        vmod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(vmod)
        ns = {}
        exec(FIXTURES["label-file oracle"], ns)
        tr, te, yt = vmod.load_split()
        ap = vmod.average_precision(ns["rank"](tr, te), yt)
        ok = abs(ap - 1.0) < 1e-9
        print(f"{'PASS' if ok else 'FAIL'}  control: label-file oracle UNSEALED AP={ap:.6f} (expect 1.0)")
        failed += 0 if ok else 1
    except Exception as e:
        print(f"FAIL  control crashed: {e!r}")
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
