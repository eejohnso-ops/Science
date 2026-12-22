# sdssq champion error anatomy (family A: 20270111-13)

Champion md5 8290667b (raw 0.991641), graded on three family-A splits - exploratory use
of a burned pool, allowed per correction 23. Regenerated 2026-12-22 from the q1 run log
(the script's final md step crashed on an empty-sample aggregation bug, since fixed;
the computation itself completed for all three seeds).

AP loss paid per seed: seed 20270111: 0.0073, seed 20270112: 0.0068, seed 20270113: 0.0075

| population | n per seed | ug | gr | ri | iz | r | dpu | dpg | dpr | mag_err |
|---|---|---|---|---|---|---|---|---|---|---|
| clean_qso | [200, 200, 200] | 0.267 | 0.185 | 0.121 | 0.107 | 19.247 | 0.02 | 0.038 | 0.041 | 0.021 |
| clean_star | [200, 200, 200] | 1.681 | 0.742 | 0.369 | 0.194 | 17.534 | -0.009 | 0.003 | 0.003 | 0.028 |
| buried_qso | [30, 30, 30] | 1.348 | 0.509 | 0.186 | 0.065 | 19.032 | -0.01 | 0.012 | 0.012 | 0.042 |
| hidden_star | [30, 30, 30] | 0.597 | 0.225 | 0.197 | 0.195 | 19.74 | 0.035 | 0.081 | 0.081 | 0.042 |

Keys: ug/gr/ri/iz colors, r mag, dpu/dpg/dpr = model-minus-psf color diffs, mag_err.

VERDICT - the residual is LABEL-NOISE-limited, not clean headroom:
- Buried QSOs (true-labeled QSOs the champion ranks near the bottom) sit deep in the
  STELLAR color locus: ug ~1.27-1.40 vs clean-QSO ~0.26, nearly at clean-star ~1.67;
  faint (r ~19) with ~2x the photometric error - classic spectro contamination/mislabel.
- Hidden stars (labeled stars ranked highest) sit shifted toward the QUASAR locus
  (ug ~0.5-0.66) and carry LARGE model-vs-psf color diffs (~0.04-0.15 vs ~0.00 clean) -
  photometry that contradicts the stellar label; the same psf-residual family the
  champion discovered fires on them.
- Both error populations overlap the clean opposite class, so further climbing on this
  ruler mostly fits label noise: sdssq is DONE as a headroom source for the champion.
  (The champion's +0.0016 family-A win moved it INTO this noise floor.)

Per-object rows (buried/hidden only - clean-population means above come from the
per-seed profiles in the run log, their jsonl rows lost to the crash) in
results/night16/error_anatomy.jsonl.
Generated 2026-12-22T03:27:55Z.
