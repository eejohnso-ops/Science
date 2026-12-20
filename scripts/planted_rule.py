#!/usr/bin/env python3
"""The planted mechanism for the goal-12 ruler.

VERSION HISTORY (pre-registration discipline):
- v1 (locked 2026-12-20, PROBED AND RETIRED): s = 1.10*sin(2.5*(u-g))
  - 0.85*(g-r)*(pr-r) + 0.45*(i-z) + N(0,0.45). Measurement killed it:
  oracle AP 0.8836, and a COLD ONE-SHOT model draft reached 0.8689
  (98.3% of oracle). A supervised contract + prior-knowledge of
  boosting/feature engineering demolishes any row-local smooth rule.
  v1 data kept in the record; v1 is not the science question.
- v2 (LOCKED 2026-12-20, before v2 calibration/asks): same row-local
  terms PLUS a CROSS-OBJECT term no row-local learner can represent:

      s = 1.10*sin(2.5*(u-g))
          - 0.85*(g-r)*(pr-r)
          + 0.45*(i-z)
          + 0.90*z(log1p(n_nb))            <- neighborhood density
          + n,  n ~ Normal(0, 0.55), seeded 20261224 pool order
      label = s > median(s)               -> prevalence ~50%

  n_nb = count of OTHER pool objects within a 3x3x3 block of 0.06-mag
  cells in (u-g, g-r, i-z) space, over the FULL pool (train+test),
  z-scored over the pool. Grid cells keyed by floor(color/0.06).
  The mechanism to INVENT: pool-level neighborhood statistics are a
  feature. Row-local trees cannot see it; the contract hands the whole
  test set in memory, so it is computable (dict binning, O(27N)).
  This is the gaia lesson transplanted: the hard part is not the
  label, it is features that require looking across objects.

Noise raised to 0.55 (v1's 0.45 left an oracle so close to cold-draft
reach that no climb room remained).
"""
import math

A_SIN, A_INTER, A_LIN, A_DENS = 1.10, -0.85, 0.45, 0.90
SIGMA = 0.55
SEED_NOISE = 20261224
CELL = 0.06


def color3(o):
    return (o["u"] - o["g"], o["g"] - o["r"], o["i"] - o["z"])


def grid_key(c, dx, dy, dz):
    return (int(math.floor((c[0] + dx * CELL) / CELL)),
            int(math.floor((c[1] + dy * CELL) / CELL)),
            int(math.floor((c[2] + dz * CELL) / CELL)))


def neighborhood_counts(objs):
    """n_nb per object: others within the 3x3x3 cell block around it."""
    cols = [color3(o) for o in objs]
    from collections import Counter
    cnt = Counter(grid_key(c, 0, 0, 0) for c in cols)
    out = []
    for c in cols:
        n = 0
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    n += cnt[grid_key(c, dx, dy, dz)]
        out.append(n - 1)          # exclude self (own cell counted)
    return out


def scores_full(objs, noises):
    """Planted s for pool order; needs noise draws (same order)."""
    n_nb = neighborhood_counts(objs)
    lg = [math.log1p(x) for x in n_nb]
    mu = sum(lg) / len(lg)
    sd = (sum((x - mu) ** 2 for x in lg) / len(lg)) ** 0.5
    out = []
    for o, l, nz in zip(objs, lg, noises):
        s = (A_SIN * math.sin(2.5 * (o["u"] - o["g"]))
             + A_INTER * (o["g"] - o["r"]) * (o["pr"] - o["r"])
             + A_LIN * (o["i"] - o["z"])
             + A_DENS * ((l - mu) / sd)
             + nz)
        out.append(s)
    return out
