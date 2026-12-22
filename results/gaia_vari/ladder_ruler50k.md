# Gaia vari_summary ladder v2 (author slice, split seed 20261222; boost v2 = logit gradient)

slice rows 50001; train 25095 / test 24906; features 56 (per-band stats + 2 color terms).

| label family | n_test | prevalence | AP random | AP logistic | AP boosted | verdict |
|---|---|---|---|---|---|---|
| in_vari_cepheid | 24906 | 0.000 | skip (prevalence) | | | |
| in_vari_ms_oscillator | 24906 | 0.001 | skip (prevalence) | | | |
| in_vari_long_period_variable | 24906 | 0.014 | 0.0156 | 0.3071 | 0.9212 | headroom candidate (spread 0.907) |
| in_vari_eclipsing_binary | 24906 | 0.151 | 0.1517 | 0.1540 | 0.4572 | hard: reference levels weak |
| in_vari_rotation_modulation | 24906 | 0.043 | 0.0445 | 0.0643 | 0.3817 | hard: reference levels weak |
| in_vari_short_timescale | 24906 | 0.025 | 0.0261 | 0.0359 | 0.3550 | hard: reference levels weak |
| in_vari_rrlyrae | 24906 | 0.017 | 0.0171 | 0.0243 | 0.6372 | hard: reference levels weak |

Generated 2026-12-22T13:46:45Z, 920s. Slice md5-pinned in data/gaia_vari/MANIFEST.
