#!/usr/bin/env python3
"""Hypergeometric enrichment tests for the label-stability study.

History (keep, it is part of the lesson): the original ad-hoc figure was
5.2e-8; an external review said the number was correct but unrecorded;
the author's first "correction" (P(X>=9), K=17) was itself wrong - it
paired the 9 from one definition (double-confirmed vindications) with
the K from another (pool-wide DR2->DR3 flips). Written 2026-12-19 after
round-2 review; a correction to the correction.

Two correctly-paired tests over the boundary set (n=185 stars where the
night-3 champion disagrees with DR2; pool = stars labeled in DR2, DR3,
and DR4, N below):

1. FLIP ENRICHMENT (the test behind the 5.4% claim):
   K = pool-wide stars whose DR3 mode differs from DR2;
   k = boundary stars among them.  P(X >= k).
2. DOUBLE-CONFIRMED ENRICHMENT:
   K = pool-wide stars where BOTH DR3 and DR4 differ from DR2;
   k = boundary stars among them.  P(X >= k).

Scope (unchanged): these show the disagreement set is ENRICHED for
catalog-vs-catalog flips versus random draws. ANY good classifier's
disagreement set is enriched for label errors; enrichment alone does
not prove the "tracks the pipeline's decision boundary" reading.
"""
import csv
from math import comb

rows = list(csv.DictReader(open("data/gaia/mode_crossmatch.csv")))

def lab(r, rel):
    pf, p1 = r[f"{rel}_pf"].strip(), r[f"{rel}_p1_o"].strip()
    if pf and p1:
        return "BOTH"
    if pf:
        return "RRab"
    if p1:
        return "RRc"
    return ""

pool = [r for r in rows if lab(r, "dr2") in ("RRab", "RRc")
        and lab(r, "dr3") and lab(r, "dr4")]
N = len(pool)
flip3 = sum(1 for r in pool if lab(r, "dr3") != lab(r, "dr2"))
both = sum(1 for r in pool if lab(r, "dr3") != lab(r, "dr2")
           and lab(r, "dr4") != lab(r, "dr2"))
n = 185  # boundary cases with DR3 present (study text)


def tail(k, K):  # P(X >= k) hypergeometric
    return sum(comb(K, i) * comb(N - K, n - i)
               for i in range(k, min(K, n) + 1)) / comb(N, n)


print(f"pool N={N} (labeled in all of DR2/DR3/DR4); boundary n={n}")
print(f"test 1  flip enrichment:      K={flip3} pool-wide DR2->DR3 flips, "
      f"observed k=10 -> P(X>=10) = {tail(10, flip3):.4e}")
print(f"          enrichment {10/n:.3%} vs {flip3/N:.3%} = {10/n/(flip3/N):.1f}x")
print(f"test 2  double-confirmed:     K={both} pool-wide (DR3&DR4 both "
      f"differ), observed k=9 -> P(X>=9) = {tail(9, both):.4e}")
