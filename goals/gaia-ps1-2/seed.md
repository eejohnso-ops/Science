Write `rank.py` - one fenced block, the whole file, nothing else.

`rank.py` must define `rank(train, test)`:

- `train`: list of `[features, label]` pairs, label 1 = Long-Period
  Variable (Gaia LPV catalog membership).
- `test`: list of `features`.
- return: a permutation of `range(len(test))` (list of ints, each exactly
  once), ordered most-LPV-like first.

You are ranking sources from the Gaia long-period-variable CATALOG
population - every source here has a PS1 (Pan-STARRS) mean-stack record
with complete 5-band statistics. Label 1 = Gaia flagged it a long-period
variable (AGB/Mira-type and other slow pulsators); label 0 = it is in the
same catalog neighborhood but NOT LPV-flagged. This is one-vs-rest within
an eligible population; prevalence ~0.45, so precision at the top
dominates. NOTE: the labels come from Gaia's variability pipeline; the
features you get are measured by a DIFFERENT instrument (PS1) - the game
is squeezing astrophysical signal out of that cross-instrument view.

`features` is a list of 32 floats. For each band in order g, r, i, z, y
(six values per band): `meanpsfmag` (mean PSF magnitude), `meanpsfmagerr`
(its error), `meanpsfmagstd` (STDEV of the source's PS1 detections -
measured variability amplitude), `meanpsfmagmin`, `meanpsfmagmax`,
`meanpsfmagnpt` (number of contributing detections). Then two totals:
`nstackdetections`, `ndetections`. All values are complete (no
placeholders). Magnitudes: SMALLER = brighter. Cross-band colors,
per-band ranges, amplitude-to-error ratios are NOT given - if they help,
build them.

Budget: sandboxed pure-python process (modules: math statistics random
itertools functools collections operator copy dataclasses typing enum re
bisect heapq array struct fractions decimal json - no numpy, no
file/network access) at a **300 s CPU** cap and 32 GiB memory. You are
offered ~36,000 training rows x 32 features. Measured on the graded
split: a plain z-scored logistic (15 epochs, all rows) hits raw AP 0.986
in ~2 seconds; a hand 60-tree gradient boost (depth 5, 15k subsample)
hits 0.984 at ~265 s - right at the cap. Simple sorts are far below:
the declared reference (max-band stdev) scores raw AP 0.518.

The pass bar is raw AP 0.9894 - deliberately set just above the best
hand references (their 6-split mean + 2 sd). You will NOT get there by
reproducing a hand model; expect to earn it with better features and/or
a more efficient learner inside the cap.

After every attempt you get structural feedback: raw AP, single-statistic
baselines, what fraction of your top 50 are real LPVs, and feature
profiles comparing your false positives to your correct hits and to the
true LPV population means. Use it.
