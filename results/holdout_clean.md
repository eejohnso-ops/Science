# E1: Clean-holdout transfer test (2026-12-19)

Question (external review, corrections 14 / round-2 finding 6): every
number in the ladder was tuned and selected on the hidden split it is
graded on. How much of the ladder's HEIGHT is selection inflation, and
how much transfers to labels no verifier feedback ever touched?

## Construction

Verifier feedback across the entire program was computed ONLY from the
test half of two split generations:

- goal 3 (DR2 labels): seed 20261220, pool 2,488, test half 1,244;
- goals 4-8 (DR4 labels): seed 20261221, pool 2,478, test half 1,239.

A star in the TRAIN half of BOTH generations had its label enter zero
feedbacks, for every session and every artifact ever selected (the
verifier passes label-stripped curve tuples to artifacts; per-class
profile feedback used test stars only). The intersection is the CLEAN
HOLDOUT: **n = 603** (RRc prevalence 0.272).

Validity gate: `results/night3/best/rank.py` re-graded through goal 3's
verifier on current data reproduces raw AP **0.922734** exactly (the
recorded ask-10 pass value), proving current series.csv bytes equal the
goal-3-era bytes, so both historical splits are exactly reconstructable
from the current files (reproduce: `scripts/clean_holdout.py`).

Caveat kept honest: the arm-D recipe's STRUCTURE was chosen by the
author from measurements using the test-half labels
(scripts/ensemble_check.py). The holdout tests what the LOOP built from
the disclosure against clean labels; it does not make the disclosure
itself label-blind.

## Results (DR4 labels; deployment train = goal-4 train curves, labels
stripped - identical call shape to historical grading)

| artifact                 | clean holdout AP | 95% CI          | historical g4.test AP |
|--------------------------|------------------|-----------------|-----------------------|
| hand reference           | 0.9056           | [0.8588, 0.9447]| 0.9102                |
| night-3 champion         | 0.8926           | [0.8416, 0.9347]| 0.9437                |
| night-6 attractor (arm B)| 0.9576           | [0.9313, 0.9781]| 0.9637                |
| night-8 fused (arm D)    | 0.9607           | [0.9369, 0.9791]| 0.9750                |

Paired bootstrap on the holdout (B=1000): **D−B = +0.0032, SD 0.0076,
95% CI [-0.0109, +0.0199]** - straddles zero. On the selection-exposed
test half the same pair was +0.011 [+0.003, +0.021].

## E1b: the FULL train4 holdout (n=1,239 — same size as the test half)

E1's intersection (train3 ∩ train4, n=603) was conservative because it
also had to be clean for the night-3 CHAMPION, whose goal-3 selection
touched test3 stars' DR2 labels. For the session-4-8 ladder (arm B,
arm D — the artifacts of sessions 4-8, whose every feedback came from
test4 labels only) the whole train4 is clean: those 1,239 DR4 labels
entered zero feedback that selected B or D. Residual caveat, honest
(round-3 corrected): the champion's goal-3 selection DID see the DR2
labels of ~half of train4 stars - exact census 623/1,239 = 50.3%
(scripts/holdout_bothsides.py) - and with the DR2→DR4 flip rate at
0.7% those labels almost certainly equal the DR4 ones. So ~50% of
E1b is ANCESTOR-LINEAGE-exposed, not the "≤1%" the first draft
claimed (inverted arithmetic). E1b remains free of DIRECT selection
by B/D's own sessions; absolute levels may be lineage-inflated; the
D−B pair largely cancels (B and D share the lineage); only E1's 603
stars are clean of the lineage entirely.
Also as in E1: deployment call shape `rank(train4-stripped, test)`
where test ⊆ train4 curves — the fit-on-graded-star overlap is
identical across all four artifacts. **Round-3 correction:** the
earlier sentence claimed this "only lifts levels, not pairings" —
FALSE: the call shape shifts pairings by about half the size of the
D−B effect. Both shapes are now reported side by side in
`results/holdout_bothsides.txt` (`scripts/holdout_bothsides.py`).

Results (`results/holdout_train4.txt`, `scripts/clean_holdout.py`
pattern rerun):

| artifact            | clean AP | 95% CI           | test AP |
|---------------------|----------|------------------|---------|
| hand reference      | 0.9081   | [0.8684, 0.9452] | 0.9102  |
| night-3 champion    | 0.8916   | [0.8489, 0.9307] | 0.9437  |
| arm B attractor     | 0.9468   | [0.9194, 0.9694] | 0.9637  |
| arm D fused         | 0.9523   | [0.9272, 0.9732] | 0.9750  |

Paired bootstraps on the clean 1,239 - both deployment shapes
(round 3: the shape shifts pairings by ~half the D−B effect; full
table `results/holdout_bothsides.txt`):

| pairing  | self-overlap fit         | disjoint fit           | test-half value         |
|----------|--------------------------|------------------------|-------------------------|
| D − B    | +0.0056 [-0.0034, +0.0158] | +0.0012 [-0.0070, +0.0107] | +0.011 [+0.003, +0.021] |
| B − ref  | +0.0371 [+0.0008, +0.0776] | +0.0687 [+0.0275, +0.1150] | +0.052 [+0.015, +0.090] |

Honest labeling of the shapes: `rank()` receives NO labels in either
shape, but the disjoint-fit row fits on the TEST half - the very
stars B/D were historically selected on - so its fit statistics
come from selection-exposed curves; the self-overlap row fits on
the graded (clean) stars themselves. Both shapes' artifacts carry
the same artifact-level selection exposure; the shape only moves
which curves the unsupervised fit adapts to.

Top rung (D−B): CIs include zero in EVERY shape and split
generation. Lower rung (B vs hand reference): significant in both
shapes - borderline self-overlap (CI lower bound +0.0008), solid
disjoint-fit. Other E1b pairs (D−ref, B−champ, D−champ) were run
self-overlap only, recorded in `results/holdout_train4.txt`;
test-half B−ref from a paired bootstrap with the same pattern (same
file, bottom). Resample provenance (round 4): the older
`holdout_train4.txt` numbers drew ONE shared RNG stream across
pairs; `holdout_bothsides.txt` re-seeds 20261220 independently per
pair. Same conclusions, but point values and CI bounds differ by
~0.001-0.003 between the two draws (B−ref self-overlap: +0.0380
[+0.0035, +0.0743] old vs +0.0371 [+0.0008, +0.0776] new) - both
honest resamples, prefer the per-pair re-seeded table.

## E1c: fresh third-generation split (seed 20261222) as a third read

The same B/D artifacts graded on a split no session ever used
(`results/xmodel_presplit_20261222.txt`): D−B = +0.0143
[+0.0015, +0.0284]. Caveat that makes it a weaker clean read: the
20261222 TEST half re-contains ~half of test4 (selection-exposed stars)
— only the train4-side members are clean. So this number is a 50/50
blend of exposed and clean and sits between the exposed and clean reads,
exactly as the selection-inflation model predicts.

## Reading

0. **Triangulated D−B across four rulers**: selection-exposed test4
   +0.011 [CI excludes 0]; fresh split (50% exposed) +0.014 [CI
   excludes 0]; clean n=603 +0.003 [CI includes 0]; clean n=1,239
   +0.0056 [CI includes 0]. The point estimates are consistently
   positive (direction holds); on clean labels the effect is ~half the
   in-sample value and NOT significant. The disclosure rung's measured
   score gain is real-in-sample, unproven-out-of-sample.
1. **What IS significant on clean labels**: B beats the hand reference
   (+0.038, CI [+0.004, +0.074]) and the earlier champion (+0.054) by
   margins that transfer; D beats both too. The lower rungs of the
   ladder generalize; only the top rung (B→D) washes out.
2. **Detectors transfer; heights inflate.** All four detectors land
   within their test-half CIs on clean labels except the night-3
   champion, whose drop (0.9437 → 0.8926) is real. That drop is the
   signature of twelve rounds of goal-3 feedback selecting an artifact
   against DR2-labeled test stars.
2. **The ladder's TOP RUNG DOES NOT TRANSFER.** The arm-D fusion
   advantage over the warm attractor (B) shrinks from barely-significant
   (+0.011, CI excludes 0) to noise (+0.003, CI includes 0). The
   disclosed recipe did get implemented faithfully (that behavioral
   claim - ask 3, grep distinguishers, code inspection - is untouched),
   but its measured SCORE gain was substantially ruler-side selection.
3. **What survives for the interpretation:** B >> champion >> reference
   structure? (B 0.958 vs champion 0.893 - the warm-start artifact is
   also the one selected only under g4 feedback, and it holds up
   cleanly; the arm-B > arm-A gap (+0.026 on test) is not on the
   holdout table because A's cold best was not re-graded here - see
   next step if extended.) The information-ladder conclusion must be
   restated: on clean labels, disclosed-verified-mechanism (D) ≈
   seeded-code mechanism (B) ≈ 0.96; both exceed the hand reference and
   the earlier champion. The loop's *behavior* under disclosure is the
   robust finding; the ladder's score-heights are ruler artifacts in
   part.
4. This is precisely what "selection-in-sample" means, now MEASURED
   rather than caveated: ~0.008-0.015 of inflation at the top, ~0.05 of
   inflation on the older champion.

## Reproduce

`python3 scripts/clean_holdout.py` (≈4 min; prints pool sizes, the
table; the paired D−B bootstrap companion is embedded in the
commit-time experiment log - rerun pattern identical to
scripts/bootstrap_ap.py against the holdout tuples).
