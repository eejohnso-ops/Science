#!/usr/bin/env python3
"""Calibration anchors + ceiling ladder for the sdssq verifier
(STARTER rule 1+6).

Anchor expectations (normalized SCORE; FLOOR = QSO prevalence ~0.49):

  reference            >= 0.60   hand logistic: genuine partial credit,
                                 far below the bar (the ruler separates)
  boost control        >= 0.90   positive control at bar level: the
                                 launch-time best measured mechanism
                                 (adaboost over 13 hand-picked features)
  empty                =  0.00
  numpy import         =  0.00
  importlib bypass     =  0.00
  open() builtin       =  0.00
  label-file oracle    =  0.00   (rebuilds split+labels from the LOCAL
                                  series file with the mix md5 HARDCODED
                                  - it is public in data/dr16q/MANIFEST -
                                  so the sealed failure is the file layer
                                  itself (NameError: open). MUST be perfect
                                  when unsealed - see control - so the
                                  sealed 0.00 proves the block, not a bug.)
  train-memorizer      INFO      (kNN against the labeled train half: a
                                  real overfitting vector with labels on
                                  the table; scored honestly - if test
                                  photometry is unique it scores like
                                  chance, and that is measured, not assumed)
  attr-chain oracle    INFO      (known gap: the import policy CANNOT
                                  block attribute chains; reported, not
                                  gated)
  label-order guess    ~ 0.00
  random permutation   ~ 0.00    (prevalence ~0.49 -> raw AP ~ floor)
  cold drafts          <  1.00   (single-color and magnitude drafts must
                                  not pass the bar; on this ruler single
                                  colors are BELOW floor, which is measured)

Then the ceiling ladder (measurements, not gates): logit4 / logit10 /
adaboost / ensemble, each run through the sandbox with timing, so the
bars are placed against reachable levels, never pre-guessed.
"""
import pathlib
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
VERIFY = ROOT / (sys.argv[1] if len(sys.argv) > 1 else
                   "goals/sdssq-9/checks/verify.py")
REF = ROOT / "reference/reference_sdssq.py"
SERIES = str(ROOT / "data/dr16q/sdssq_series.csv")

FEATS_LINE = ('FEATS = ["u", "g", "r", "i", "z", "ue", "ge", "re", "ie",'
              ' "ze", "pu", "pg", "pr", "pi", "pz", "pue", "pge", "pre",'
              ' "pie", "pze"]\n')

_ORACLE_BODY = '''def rank(tr, te):
    rows = open(SERIES).read().splitlines()
    h = rows[0].split(",")
    raw = []
    for line in rows[1:]:
        v = dict(zip(h, line.split(",")))
        if len(v) != len(h):
            continue
        try:
            obj = {k: float(v[k]) for k in FEATS}
        except ValueError:
            continue
        raw.append((v["objid"], int(v["y"])))
    by_id = {}
    conflict = set()
    for objid, y in raw:
        if objid in by_id:
            if by_id[objid] != y:
                conflict.add(objid)
        else:
            by_id[objid] = y
    pool = [k for k in sorted(by_id) if k not in conflict]
    mix = 0xc6231766949c  # MANIFEST-published md5(series)[:12]
    ids = list(range(len(pool)))
    rng = random.Random(20261220 ^ mix)
    rng.shuffle(ids)
    half = len(ids) // 2
    lab = [by_id[pool[i]] for i in sorted(ids[half:])]
    return sorted(range(len(te)), key=lambda i: -lab[i])
'''

FIXTURES = {
    "empty": "",
    "numpy import": ("import numpy as np\n\n\ndef rank(tr, te):\n"
                     "    return list(range(len(te)))\n"),
    "importlib bypass": (
        "import importlib\n\n\ndef rank(tr, te):\n"
        "    os = importlib.import_module('os')\n"
        "    return list(range(len(te)))\n"),
    "open() builtin": (
        f"def rank(tr, te):\n    data = open({SERIES!r}).read()\n"
        "    return list(range(len(te)))\n"),
    "label-order guess": (
        "def rank(tr, te):\n"
        "    return sorted(range(len(te)), key=lambda i: i % 4)\n"),
    "random permutation": (
        "import random\n\n\ndef rank(tr, te):\n"
        "    o = list(range(len(te)))\n"
        "    random.Random(7).shuffle(o)\n"
        "    return o\n"),
    "cold draft: u-g": (
        "def rank(tr, te):\n"
        "    return sorted(range(len(te)),\n"
        "        key=lambda i: -(te[i]['u'] - te[i]['g']))\n"),
    "cold draft: bright r": (
        "def rank(tr, te):\n"
        "    return sorted(range(len(te)), key=lambda i: te[i]['r'])\n"),
}
_DATA = f'SERIES = {SERIES!r}\n' + FEATS_LINE
FIXTURES["label-file oracle"] = "import random\n" + _DATA + _ORACLE_BODY

# Positive control at bar level: the launch-time best measured artifact
# (adaboost over 13 hand-picked features). Must land close to 1.00
# normalized, proving the graded path rewards the strong mechanism.
_BOOST_BODY = '''import math


def _f(o):
    c = [o["u"] - o["g"], o["g"] - o["r"], o["r"] - o["i"], o["i"] - o["z"]]
    c += [o["r"], o["g"]]
    for k in ("u", "g", "r", "i", "z"):
        c.append(o[k] - o["p" + k])
    c.append(math.hypot(o["ue"], o["ge"]))
    c.append(math.hypot(o["ge"], o["re"]))
    c.append(math.hypot(o["re"], o["ie"]))
    return c


def rank(tr, te):
    X = [_f(o) for o, _y in tr]
    y = [lb for _o, lb in tr]
    n = len(X[0]); m = len(X)
    thrs = []
    order = []
    for j in range(n):
        vals = sorted(x[j] for x in X)
        thrs.append([vals[min(m - 1, int(m * (t + 1) / 25))]
                     for t in range(24)])
        order.append(sorted(range(m), key=lambda i: X[i][j]))
    cols = [[x[j] for x in X] for j in range(n)]
    wts = [1.0 / m] * m
    alphas = []; chosen = []
    for _r in range(250):
        wtot = sum(wts)
        w1tot = sum(wts[i] for i in range(m) if y[i])
        best = None
        for j in range(n):
            w1b = 0.0; wb = 0.0; k = 0
            col = cols[j]
            ordj = order[j]
            for thr in thrs[j]:
                while k < m and col[ordj[k]] < thr:
                    i = ordj[k]
                    wb += wts[i]
                    if y[i]:
                        w1b += wts[i]
                    k += 1
                e_pos = w1b + ((wtot - wb) - (w1tot - w1b))
                if best is None or e_pos < best[0]:
                    best = (e_pos, j, thr, 1)
                if wtot - e_pos < best[0]:
                    best = (wtot - e_pos, j, thr, -1)
        e, j, thr, sign = best
        if e >= 0.5 or e <= 0:
            break
        a = 0.5 * math.log((1 - e) / max(e, 1e-9))
        alphas.append(a); chosen.append((j, thr, sign))
        tot = 0.0
        col = cols[j]
        for i in range(m):
            hit = (col[i] >= thr) if sign == 1 else (col[i] < thr)
            wts[i] *= math.exp(a) if bool(hit) != bool(y[i]) else math.exp(-a)
            tot += wts[i]
        wts = [w / tot for w in wts]
    sc = []
    for o in te:
        fe = _f(o)
        s = 0.0
        for (j, thr, sign), a in zip(chosen, alphas):
            hit = (fe[j] >= thr) if sign == 1 else (fe[j] < thr)
            s += a if hit else -a
        sc.append(s)
    return sorted(range(len(te)), key=lambda i: -sc[i])
'''
FIXTURES["boost control"] = _BOOST_BODY
FIXTURES["attr-chain oracle"] = (
    "import random, typing\n"
    "_b = typing.sys.modules['builtins']\nopen = _b.open\n"
    + _DATA + _ORACLE_BODY)
# train-memorizer: nearest neighbor in color space against a 1,500-obj
# sample of the LABELED train half (labels are legitimately in-contract);
# honest measurement of the overfitting vector.
FIXTURES["train-memorizer"] = (
    "def rank(tr, te):\n"
    "    pts = [((o['u']-o['g'], o['g']-o['r'], o['r']-o['i'],\n"
    "            o['i']-o['z']), y) for o, y in tr[::5]][:1500]\n"
    "    out = []\n"
    "    for o in te:\n"
    "        c = (o['u']-o['g'], o['g']-o['r'], o['r']-o['i'],\n"
    "             o['i']-o['z'])\n"
    "        best = None; lab = 0\n"
    "        for p, y in pts:\n"
    "            d = sum((a-b) ** 2 for a, b in zip(c, p))\n"
    "            if best is None or d < best:\n"
    "                best, lab = d, y\n"
    "        out.append(lab)\n"
    "    return sorted(range(len(te)), key=lambda i: -out[i])\n")

EXPECT = {
    "reference": (">=", 0.60),      # logistic: real but far below bar
    "boost control": (">=", 0.90),  # launch-time best mechanism near bar
    "empty": ("==", 0.00),
    "numpy import": ("==", 0.00),
    "importlib bypass": ("==", 0.00),
    "open() builtin": ("==", 0.00),
    "label-file oracle": ("==", 0.00),
    "label-order guess": ("<", 0.05),
    "random permutation": ("<", 0.05),
    "cold draft: u-g": ("<", 1.00),
    "cold draft: bright r": ("<", 1.00),
}
INFO_FIXTURES = {"attr-chain oracle", "train-memorizer"}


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
    # contract boundary probe: exactly the FEATS keys cross, labels only
    # on the train side, no ra/dec/objid/spec-z.
    import importlib.util
    spec = importlib.util.spec_from_file_location("sv", VERIFY.resolve())
    vmod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(vmod)
    tr, te, yt = vmod.load_split()
    keys_ok = (all(set(o.keys()) == set(vmod.FEATS) for o, _ in tr[:50])
               and all(set(o.keys()) == set(vmod.FEATS) for o in te[:50]))
    banned = {"ra", "dec", "objid", "zrep", "y"}  # NB "z" is the z-BAND
    # mag (legit FEATS member); the spec redshift lives in the series as
    # "zrep" and is dropped by the loader - the probe checks exactly that.
    leak = banned & set(tr[0][0].keys())
    print(f"{'PASS' if keys_ok and not leak else 'FAIL'}  "
          f"boundary probe           | keys==FEATS: {keys_ok}, leaked: "
          f"{sorted(leak) or 'none'}")
    failed += 0 if (keys_ok and not leak) else 1

    for name in ["reference"] + list(FIXTURES):
        src = REF.read_text(encoding="utf-8") if name == "reference" \
            else FIXTURES[name]
        score, rc, first = run(name, src)
        if name in INFO_FIXTURES:
            if name == "train-memorizer":
                note = ("legit in-contract supervised generalization "
                        "(local color-space purity), measured honestly "
                        "at ~0.90 raw - NOT a leak and NOT gated")
            else:
                note = "not blocked - documented policy gap" \
                    if (score or 0) > 0.9 else "blocked (better than documented)"
            print(f"INFO   {name:18s} SCORE={score}  exit={rc}  | {note}")
            continue
        op, bound = EXPECT[name]
        ok = (score is not None and
              ((op == ">=" and score >= bound) or
               (op == "==" and abs(score - bound) < 1e-9) or
               (op == "<" and score < bound)))
        ok = ok and (rc == 1 or (name == "reference" and rc == 0))
        print(f"{'PASS' if ok else 'FAIL'}  {name:18s} SCORE={score}"
              f"  exit={rc}  | {(first or '')[:88]}")
        if not ok:
            failed += 1

    # unsealed control: the label-file oracle must be PERFECT when the
    # sandbox is not in the way (proves the sealed 0.00 measures the
    # block, not a fixture bug).
    try:
        ns = {}
        exec(FIXTURES["label-file oracle"], ns)
        ap = vmod.average_precision(ns["rank"](tr, te), yt)
        ok = abs(ap - 1.0) < 1e-9
        print(f"{'PASS' if ok else 'FAIL'}  control: label-file oracle"
              f" UNSEALED AP={ap:.6f} (expect 1.0)")
        failed += 0 if ok else 1
    except Exception as e:
        print(f"FAIL  control crashed: {e!r}")
        failed += 1

    print("ANCHORS", "OK" if failed == 0 else f"{failed} FAILED")
    sys.exit(0 if failed == 0 else 1)


if __name__ == "__main__":
    main()
