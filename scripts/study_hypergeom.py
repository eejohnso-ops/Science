#!/usr/bin/env python3
"""Hypergeometric enrichment test for the label-stability study
(pinned here after external review 2026-12-19, which correctly noted the
p=5.2e-8 quoted in the record was computed ad hoc and unrecorded).

Test: the champion's boundary-disagreement set (185 stars where the
night-3 champion disagrees with DR2) contains all 9 stars that BOTH DR3
and DR4 side against DR2 on. Pool: 2,478; such double-confirmed flips in
the whole pool: 17. Hypergeometric tail P(X >= 9 | draw 185 from 2478
with 17 marked).

Scope note (also from the review): this only shows the boundary set is
ENRICHED for catalog-vs-catalog flips versus a random subset. ANY good
classifier's disagreement set is enriched for label errors; the test
does not, by itself, show the detector tracks the pipeline's decision
boundary.
"""
from math import comb

N, K, n, k = 2478, 17, 185, 9  # pool, marked, drawn, observed

p = sum(comb(K, i) * comb(N - K, n - i) for i in range(k, min(K, n) + 1)) / comb(N, n)
print(f"N={N} pool, K={K} double-confirmed flips, n={n} boundary set, k={k} observed")
print(f"hypergeometric tail P(X >= {k}) = {p:.4e}")
