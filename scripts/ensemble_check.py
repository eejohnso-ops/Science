#!/usr/bin/env python3
"""Author-side ensemble check on the DR4 ruler (goals 4-7 split).

Combines the two complementary detector families we own - the evolved
fold+pseudo-label champion and the hand moment-blend reference - by
weighted rank-average. Both are graded through the sandbox first; the
ensemble arithmetic is pure post-processing.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "goals", "rrlyrae-modes-dr4-hint", "checks"))
import verify  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    train, test, y = verify.load_split()
    o1, e1 = verify.run_artifact(os.path.abspath(
        os.path.join(ROOT, "results/night6/best/rank.py")), train, test)
    o2, e2 = verify.run_artifact(os.path.abspath(
        os.path.join(ROOT, "reference/reference_mode.py")), train, test)
    if e1 or e2:
        raise SystemExit(f"sandbox errors: {e1!r} {e2!r}")
    n = len(test)
    print("champion raw      %.6f" % verify.average_precision(o1, y))
    print("reference raw     %.6f" % verify.average_precision(o2, y))
    r1, r2 = [0] * n, [0] * n
    for k, i in enumerate(o1):
        r1[i] = k
    for k, i in enumerate(o2):
        r2[i] = k
    for w, name in ((1, "rank-avg"), (2, "2:1 champ:ref"), (3, "3:1 champ:ref")):
        avg = sorted(range(n), key=lambda i: w * r1[i] + r2[i])
        print("%-14s raw %.6f" % (name, verify.average_precision(avg, y)))


if __name__ == "__main__":
    main()
