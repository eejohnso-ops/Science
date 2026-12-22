# Gaia vari_summary ladder (author slice, split seed 20261222)

slice rows 50001; train 24894 / test 25107; features 56 (per-band stats + 2 color terms).

| label family | n_test | prevalence | AP random | AP logistic | AP boosted | verdict |
|---|---|---|---|---|---|---|
| in_vari_long_period_variable | 25107 | 0.017 | 0.0169 | 0.1852 | 0.0170 | hard: reference levels weak |
| in_vari_eclipsing_binary | 25107 | 0.169 | 0.1687 | 0.4961 | 0.1662 | hard: reference levels weak |
| in_vari_rotation_modulation | 25107 | 0.190 | 0.1911 | 0.1731 | 0.1986 | hard: reference levels weak |
| in_vari_short_timescale | 25107 | 0.080 | 0.0804 | 0.0938 | 0.0790 | hard: reference levels weak |
| in_vari_rrlyrae | 25107 | 0.003 | skip (prevalence) | | | |
| in_vari_cepheid | 25107 | 0.000 | skip (prevalence) | | | |
| in_vari_ms_oscillator | 25107 | 0.007 | 0.0065 | 0.1481 | 0.0066 | hard: reference levels weak |

Generated 2026-12-22T04:23:47Z, 696s. Slice md5-pinned in data/gaia_vari/MANIFEST.
