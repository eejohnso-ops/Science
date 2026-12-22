# Gaia LPV error anatomy (author side, ruler50k, split seed 20261222)

model A = ladder recipe (60 trees d5): AP 0.9212; model C = deep probe (150 trees d6, full train): AP 0.9290.

precision@400 = 0.792; first FP at ranks 95, 156, 307, 424, 533

missed LPVs (rank>400): 34 (rank median 598, max 24104); top-400 FPs (non-LPV ranked high): 400

contradiction score (fraction of 5 nearest OPPOSITE-label neighbors closer than typical same-label NN; 0 = label-safe, 1 = label contradicted):
- missed LPVs vs train non-LPVs: mean 0.800
- top FPs vs train LPVs: mean 0.001

typical NN^2 distances: LPV->LPV median 7.0, nonLPV->nonLPV median 3.8

Reading: high contradiction scores mean the residual is label noise or feature-insufficiency (the sdssq anatomy pattern that closed that arc); low scores mean the model misses are findable structure. C vs A shows what brute force on the SAME features buys.

Generated 2026-12-22T15:04:51Z, 1918s.
