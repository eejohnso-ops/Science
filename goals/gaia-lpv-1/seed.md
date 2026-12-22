Write `rank.py` - one fenced block, the whole file, nothing else.

`rank.py` must define `rank(train, test)`:

- `train`: list of `[features, label]` pairs, label 1 = Long-Period Variable.
- `test`: list of `features`.
- return: a permutation of `range(len(test))` (list of ints, each exactly
  once), ordered most-LPV-like first.

You are ranking Gaia DR3 sources by likelihood of being a **long-period
variable** (a large class: AGB/Mira-type and other slow pulsators, plus
long-period eruptives) versus everything else in this population. This is
one-vs-rest: a source not flagged LPV may still be variable in another way.
Scoring is average precision on the returned ranking; prevalence is ~1.4%,
so precision at the top dominates the score.

`features` is a list of 54 floats - 18 variability statistics measured in
each of three Gaia bands. For each band (suffix `g_fov`, `bp`, `rp`), in
order: `num_selected`, `mean_obs_time`, `time_duration`, `min_mag`,
`max_mag`, `mean_mag`, `median_mag`, `range_mag`, `trimmed_range_mag`,
`std_dev_mag`, `skewness_mag`, `kurtosis_mag`, `mad_mag`, `abbe_mag`,
`iqr_mag`, `stetson_mag`, `std_dev_over_rms_err_mag`, `outlier_median`.
Missing measurements are encoded as 0.0. Cross-band colors and ratios are
NOT given to you - if they help, build them.

Budget: your code runs in a sandboxed pure-python process (modules:
math statistics random itertools functools collections operator copy
dataclasses typing enum re bisect heapq array struct fractions decimal
json - no numpy, no file/network access) at a **240 s CPU** cap and 32 GiB
memory. ~25,000 training rows x 54 features: naive deep tree ensembles
will NOT fit the cap; SGD-style linear models over subsamples comfortably
do. A reference plain logistic regression (z-scored, 12 epochs) measures
raw AP 0.181 on the graded split and finishes in 5 seconds -
leaving you nearly the whole cap for something better.

The pass bar is raw AP 0.9400. Hand-built references on this data reach
0.921 with a 60-tree gradient boost (too slow for the cap as-is). The
bar sits deliberately above what hand models achieve: expect to earn it
with better features and an efficient learner, not with more of the same.

After every attempt you get structural feedback: raw AP, single-statistic
baselines, what fraction of your top 50 are real LPVs, and feature
profiles comparing your false positives to your correct hits and to the
true LPV population means. Use it.
