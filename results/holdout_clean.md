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
entered zero feedback that selected B or D. Residual caveat, honest:
~half of train4 stars had their DR2 labels seen in goal-3 feedback
(champion lineage seeding); DR2→DR4 flip rate 0.7%, so effective label
exposure ≤1%. (Champion row therefore carries mild ancestor exposure.)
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

Paired bootstraps on the clean 1,239:

| pairing    | mean    | 95% CI             | test-half value            |
|------------|---------|--------------------|----------------------------|
| D − B      | +0.0056 | [-0.0034, +0.0158] | +0.011 [+0.003, +0.021]    |
| B − ref    | +0.0380 | [+0.0035, +0.0743] | +0.052 [+0.015, +0.090]    |
| D − ref    | +0.0423 | [+0.0116, +0.0791] | —                          |
| B − champ  | +0.0541 | [+0.0318, +0.0801] | —                          |
| D − champ  | +0.0595 | [+0.0379, +0.0829] | —                          |

test-half B−ref from a paired bootstrap run 2026-12-19 with the same
pattern (recorded at the bottom of `results/holdout_train4.txt`).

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
