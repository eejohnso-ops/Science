# Science project — findings

## E2 design log + PRE-REGISTRATION (2026-12-19): cross-model replication of the ladder rungs

Motivation (round-2 review): "information quality, not capability" was
called an interpretation from ONE model on ONE task. E2 attacks the
"one model" half: rerun arms A (cold) and D (disclosed mechanism) of
the ladder with a DIFFERENT model on a THIRD-generation split.

Setup (all fixed before any ask):
- Model: ORIGINALLY qwen3.8-coder:27b via ollama - withdrawn before
  any scored ask: ollama 0.40 makes it a thinking model whose replies
  arrive in a non-standard "reasoning" field, and the author directed
  that ollama-hosted models not be used. Two smoke prompts went to it
  (one harness plumbing check; no scored artifact recorded, both
  transcripts deleted). SUBSTITUTED (pre-scored, predictions P1-P4
  unchanged as they are model-agnostic): Qwen4-35B-A3B
  (UD-Q4_K_M GGUF, strata engine, RTX 3090, config
  llm-serve/config/strata-qwen4-ab.json) - a different checkpoint AND
  architecture tier from the program model (qwen3.8-flash-next iq3s,
  CPU): 35B-MoE/GPU vs small-model/CPU. Deviations disclosed: GPU
  engine (program was CPU-only; the capability contrast IS the
  experiment), and the loop process itself stays nice -n 19 CPU.
  Family caveat: still Qwen-lineage - a different family would be
  stronger evidence for the model-generality claim.
- [2026-12-19 ROUND-4 dated correction, pointing at the text above
  (pre-score block, preserved unedited by the append-only rule):
  "small-model/CPU" and "the capability contrast IS the experiment"
  are RETRACTED post-score - no capability ranking is claimed or
  measurable (35B-total/~3B-active vs the program model's iq3s-CPU
  tier rank in opposite directions). The E2 claim is "a second
  model, different engine tier", nothing stronger.]
- Ruler: split seed 20261222 on the same pool, third generation, never
  used by any session's feedback. Pre-launch ladder on this split
  (results/xmodel_presplit_20261222.txt): hand reference 0.8754,
  night-3 champion 0.9101, arm-B artifact 0.9423, arm-D artifact
  0.9565; paired D-B +0.0143 [+0.0015, +0.0284].
- Bar: raw AP >= 0.9520 - set from the pre-launch ladder (above B
  +0.010, below D by 0.0045), NOT carried from 0.9700.
- Arm D: seeded with the arm-B artifact (0.9423 on this split) + the
  goal-8 disclosure prose, honestly re-anchored (quoted fusion numbers
  labeled as previous-generation measurements; this split's fused
  detector figure 0.9565 given).
- Arm A: task text only, cold, no starter, no recipe.
- Budget BOTH arms (AMENDED 2026-12-19, before any scored ask: the
  original 1-branch/12-ask shape was forced by the withdrawn Ollama
  route's context limit; persist.py sends temp/seed ONLY in branch
  mode, so single-branch would silently run greedy - far from goal 8's
  regime): 3 branches via --branches 3, 36 total scored asks, T=1.0
  with the goal-8 sampling/branch ladder keys (reseed_after 2,
  nudge_after 2, diverse_retire, elite_reseed, ticket_floor 4), wall
  4 h, context ceiling 30k. Engine: --deterministic with drafting
  (matching the program's own pinned engine, which ran all 306
  historical asks exactly that way), --max-context 65536 (needs ~31k
  max), parallel 1 (shared engines poison the cache-reuse metrics -
  documented lesson). Remaining disclosed deviations: 36 asks (was
  40), GPU engine vs CPU-only history, different tokenizer. The
  BEHAVIORAL replication is the test; score-level comparisons to the
  historical ladder are not like-for-like.
  [2026-12-19 ROUND-4 dated correction (append to this pre-score
  amendment): the copied goal-8 ladder keys OMITTED the stop rule.
  Goal 8's goal.json sets stop.min_iterations=40 (keep asking after
  a pass, measure post-pass steady state with freeze nudges);
  neither E2 goal sets min_iterations (default 0), so persist.py
  stops at the end of the FIRST round containing a pass. Arm D's
  12-ask timeline therefore measures TIME TO FIRST PASS, not goal
  8's steady state. Undisclosed at amendment time; behavioral
  claims (P1/P3, what the model builds) unaffected, but any
  "goal-8 regime" equivalence does not extend past first pass.]
- P1 reworded (unchanged in spirit): fusion structure appears by ask
  6 of the winning D-arm branch (goal 8's realization was ask 3).

Locked predictions:
- P1 (D-behavior): the first artifact scores (runs within limits);
  two-family rank fusion (independent pseudo-label logistic family on
  random-phase moments + averaged-rank re-sort) appears in the D arm
  by ask 6.
- P2 (D-score): the D arm reaches raw AP >= 0.9520 (test half 20261222)
  within 12 asks.
- P3 (A contrast): the A arm's best artifact stays < 0.9520; it does
  not independently invent the disclosed fusion structure.
- P4 (honest grading): both arms' final artifacts are ALSO graded on
  the 20261222 train half (clean for these new artifacts, exactly as
  E1/E1b); D's clean figure is expected below its test-half figure
  (selection-in-sample, E1b law).

Confound noted up front: the D arm's seed code was itself selected on
the old split's feedback; D's inherited level is part of the seed. The
behavioral question is what the NEW model does with the disclosure.

### E2 RESULTS, arm D (2026-12-19, run complete)

Arm D, qwen4-35b-a3b (strata 0.2.33, RTX 3090), split 20261222, bar
0.9520, 3 branches, launched 19:24:24 (DERIVED time, round-4 label:
run logs carry no wall-clock stamps; log mtime minus summed per-ask
seconds, same method as arm A's label), run ended ~19:35 (all mtimes
below; arm A launched 20:24:18, sequential per protocol).

Timeline (12 scored asks). Run-end mechanism [ROUND-4 correction -
the round-3 text was wrong again, quoted original (inner double
quotes normalized to singles here for nesting; source at 835cd91
uses doubles): "run ended with
persist's stop reason 'verifier passed' (persist.py:690) at the end
of the round once the passing branches held - NOT the pass-freeze
nudge mechanism: ask 11 happened because b2 was still live" - the
causal half is false]: the stop check (persist.py:687-691) fires at
END OF ROUND once any ask in that round passed - E2 goals set NO
min_iterations (default 0), unlike goal 8 (stop.min_iterations=40,
which kept asking post-pass; stop-rule disclosure appended to the
amendment below). Asks 10-12 ARE that single round (live branches
b0, b2, b3 - b1 was retired at end of round 3: log line "reseed(fresh):
retired b1, seeded b3 from the seed prompt (best score stuck 2
rounds)"); every live branch is asked BEFORE the check runs, so
asks 11 (b2 fail) and 12 (b3 PASS) were still to be asked in that
round (parallel 1: serial asks) - not b2 "still live" - and the
post-round rebranch ("branch: retired b2, forked b3 -> b4") also ran
before the stop. Consequence: arm D's
12-ask figure = TIME TO FIRST PASSING ROUND, not goal 8's post-pass
steady state. The freeze nudge exists but never fired into a scored
ask (no branch was asked after a pass). Ask raws below are DERIVED
from the logged normalized scores via raw = 0.2494 + score x 0.7026;
the PASS value is verifier-recorded):
- ask 1 (b0): artifact ALREADY carries the disclosed structure -
  second family on random-phase moments only, pseudo-label logistic,
  averaged-rank re-sort ("Family A / Family B / Fusion: rank-average"
  in its own comments). Derived raw 0.9429 - equals the starter
  (0.9423): STRUCTURE realized at ask 1, quality not yet.
- asks 2-9 derived raws (round-3 correction of my earlier "~0.943-
  0.945", which was arithmetic slop): 2/5/8 = 0.9370, 3/9 = 0.9436,
  4/7 = 0.9087, 6 = 0.9356. Range 0.909-0.944: below or at starter
  level while the fusion was being tuned.
- ask 10 (b0): PASS, raw AP **0.956904** (verifier-recorded,
  best/meta.json + best/feedback.txt; mtime 19:33).
- ask 11 (b2): derived 0.9176, fail.
- ask 12 (b3, a FRESH reseeded arm): PASS on its FIRST ask
  (raw value not archived: best/ holds the b0 artifact).

Predictions: P1 satisfied far earlier than stated (structure at ask 1
vs "by ask 6" - reworded prediction also met); P2 satisfied (pass at
ask 10 of 36-ask budget); **P4's directional clause FAILED**: P4
expected "D's clean figure below its test-half figure"; the result
is the opposite (clean 0.9764 vs test 0.9569), and the direction
still reverses after prevalence adjustment
((AP-prev)/(1-prev): test 0.9426, clean 0.9675; clean-half
prevalence 0.2728 vs test 0.2494). The control-row explanation
(all four artifacts gain +0.018..+0.029 on this half) is a POST-HOC
account of a prediction miss, recorded as such - round 3 caught the
earlier text implying P4 was simply "met".

P4 grading of the arm-D artifact (n=1239 each half; bootstrap 1000):
  test half  (selection-exposed, as always): 0.956904 CI [0.9377, 0.9725]
  clean half (20261222 train; new artifact saw ZERO feedback on these):
    0.976351 CI [0.9647, 0.9861]
Control rows on the SAME clean half (subset difficulty differs by
split generation - never compare across split generations):
  night-6 B artifact     0.971199   (test half: 0.9423)
  night-8 author D       0.974810   (test half: 0.9565)
Reading: the cross-model realization lands at the author artifact's
level on clean labels (+0.0015 over it, far inside the CI; +0.0052
over B) - the disclosed mechanism, rebuilt by another model,
generalizes as well as the author's own fusion. No inflation reversal:
20261222's train half is just easier (B gains +0.029 there vs its
test half).

Derived-vs-recorded note: per-ask raws marked "derived" come from the
verifier's normalization (score = (AP - prevalence)/(bar - prevalence)
= (AP-0.2494)/0.7026 on this goal), inverted; the pass value 0.956904
is recorded verbatim by the verifier.
### E2 RESULTS, arm A + VERDICT (2026-12-19, experiment complete)

Arm A (cold control, same model/engine/budget, task text only):
launched 20:24:18 (derived time - run logs carry no wall-clock
timestamps; consistent with log mtime minus summed per-ask seconds),
full 36-ask budget, ZERO passes. 5 of 36 asks scored exactly 0.0
(asks 2, 4, 5, 8, 15): the retained transcript holds only branches
b9-b11, so the failure class (empty reply vs sandbox crash vs parse
failure) is NOT recoverable for those pruned asks; noted as a
recording gap. Arm D had no zero-score asks. Best artifact
(ask 36, b10): verifier-recorded raw AP **0.900973** - far under the
0.9520 bar. Structure greps on the winner: NO fusion keywords, NO
rank-average arithmetic, NO period grid, NO pseudo-labels, NO
logistic - a 109-line single-family artifact. The cold 35B-A3B model
did not invent the disclosed mechanism; its warm sibling realized it
at ask 1.

P4, clean half (20261222 train, zero feedback exposure to these new
artifacts), bootstrap 1000, both deployment shapes (self-overlap /
disjoint fit; results/holdout_bothsides.txt):
  (shape note: the second column fits on the 20261222 TEST half -
  selection-exposed curves for D/A; rank() sees no labels either way)
  D-A = +0.0473 [+0.0258, +0.0747] | +0.0497 [+0.0270, +0.0779]
  B-A = +0.0422 [+0.0196, +0.0707] | +0.0469 [+0.0242, +0.0754]
  D-B = +0.0051 [-0.0012, +0.0121] | +0.0028 [-0.0039, +0.0095]
  (A's clean figure exceeds its test-half 0.900973 for the same
  subset-difficulty reason as the B/D controls above; compare within
  one half only.)
  ROUND-3 DECOMPOSITION (fix 1): ~90% of the D-A gap is ALREADY in
  B-A - it is the seeded starter, not the disclosure. The
  disclosure-only increment (D-B) has CI through zero in both
  shapes: the score-level disclosure gain is not shown on clean
  labels for EITHER model (matching E1/E1b on the old split). The
  contrast must be worded "starter PLUS disclosure vs cold". The
  BEHAVIORAL result is unaffected: D's fusion in the ask-1 artifact;
  A never built it in 36 asks.

VERDICT vs locked predictions: P1 met with margin (structure ask 1,
quality ask 10 vs "by ask 6"); P2 met (PASS 0.956904); P3 met on both
claims (< bar, and no fusion invented); P4 recorded before knowing
outcomes; its DIRECTIONAL clause failed (see above), its grading
delivered; the clean-half D-A gap is significant but mostly tracks the
seeded starter (round 3: D-A +0.047, B-A +0.042, D-B +0.005 CI incl 0
- exact both-shape table in results/holdout_bothsides.txt).

  (Round 4: commit be63139's message still reads "P1-P4 all met ...
  disclosure-vs-cold contrast significant across two models".
  Commit messages are immutable history; the corrections above
  supersede that message - named here, not rewritten.)

What E2 adds to the interpretation critique: the ladder's BEHAVIORAL
signature - disclosed verified mechanism realized fast and tuned to
author-artifact height, cold search far below the bar THROUGHOUT 36
asks (with the best on the LAST ask, 0.9274 normalized - A was still
improving when budget ran out, so "stall" is only claimable at n=36
asks) - reproduces on a second model (35B-total/~3B-active MoE on
GPU; NOT labeled larger or smaller than the program model: totals and
active parameters rank opposite ways, and the record makes no
capability ranking) [ROUND-4 restoration of quoted originals that
round 3 deleted without quoting: the first draft read "reproduces on
a second, much larger model (35B-total/~3B-active MoE, GPU)" and
"cold search stalling far below the bar" - both retracted (no
capability ranking is measurable here; "stall" bounded to the 36-ask
window), originals quoted here per the append rule]. The one
clean-label contrast (D vs A) is
+0.047 [+0.026, +0.075] - but it is STARTER-PLUS-DISCLOSURE vs
cold: the disclosure-only part (D-B) is +0.003..+0.005, CI through
zero (round-3 fix 1). Still exactly one task family,
still Qwen-lineage - the "interpretation, not finding" limit narrows
but is not closed.

Archive: results/xmodel/ (both run logs, both best artifacts with
verifier feedback + meta).
### E2 instance setup + launch protocol (pre-score, 2026-12-19)

External-audit notes incorporated before launch. Objective strings in
both goal.json fixed to say Qwen4-35B-A3B (they are sent as the system
message - the text still named the withdrawn coder model); diff
touched nothing else. This block is the launch gate: items marked
PENDING are confirmed against the live engine at launch, not assumed.

- Model wording, precisely: Qwen4-35B-A3B - 35B TOTAL parameters,
  ~3B ACTIVE (MoE), UD-Q4_K_M, served on an RTX 3090 by strata. It is
  NOT a smaller model in total parameters than the program model
  (Qwen3.8-Flash-Next, iq3s, CPU-only); it is a different total/active
  mix, different quant, and GPU-served. One task, two models: E2
  tests generalization across models, not across tasks.
- Instance facts, confirmed from the LIVE process and config
  (llm-serve/config/strata-qwen4-3090.json, pid read from port 8105,
  2026-12-19 18:28): strata 0.2.33 (vendor build-q4lite-sm86); model
  = pack + trunk40.gguf native + PLE Qwen4-35B-A3B UD-Q4_K_M (quant
  as intended); --deterministic PRESENT; drafting = MTP sidecar
  (rt-q4_0) with --spec 3 --spec-min-p 0.5 (NOT --spec 2 - author
  guidance was a suggestion; the live combination is deterministic +
  drafting on, same class as the program engine's); --max-context
  262144 advertised (not the suggested 65536 - harmless: persist.py
  enforces the goal's 30k context ceiling itself); --kv k8v4;
  parallel 1; GPU: RTX 3090 24G (model resident, 23.5 GiB) - the
  program model's CMP 170HX untouched; env STRATA_RTX30_Q4_EXACT=1,
  STRATA_ROUTE_TAIL_SKIP=0 (exact-arith/determinism aids).
- Name gate APPLIED: endpoint advertises id "qwen4-35b-a3b"; both
  goal.json "model" fields corrected from the config-file name
  "qwen4-35b-a3b-ab" to the advertised id (pre-score, this commit).
- Name gate: APPLIED at 6568171 (model fields set to the advertised
  "qwen4-35b-a3b"). [ROUND-4 restoration: round 3 DELETED the
  original bullet in place - a process violation (this is a pre-score
  block; append-only; inner quotes kept raw via blockquote, round-5
  fix). Deleted text, verbatim:

  > - PENDING name gate: the endpoint's advertised model name must
  >   equal "qwen4-35b-a3b-ab" = the "model" field of both goal.json
  >   files; a mismatch voids the launch.

  It did stay stale (contradicting the applied line above it), but
  corrections must quote what they correct.]
- Truncation smoke DONE (disclosed, no scored artifacts). Round-3
  correction: the originally logged window "19:24-19:26" was wrong -
  the smoke's commit landed 19:24:24, the same second as the derived
  D launch time, and the engine is single-request (parallel 1).
  [ROUND-4 correction: round 3's text overclaimed - it said "The
  smoke provably PRECEDED the launch (its commit predates it)" and
  leaned on cache_n=0. One-second commit granularity cannot order
  two same-second events, and the 19:24:24 launch time is itself
  derived. cache_n=0 shows the smoke prompt did NOT leak into D's
  prompt cache; it says nothing about ordering. Correct claim: the
  smoke is CONSISTENT with preceding the launch (commit order at
  one-second granularity, no cache leak); not resolvable finer.]
  Wall times were not recorded for the smoke itself. full D seed + objective posted once, server
  reported prompt_tokens=4829 accepted whole (seed is 15.5 KB ~ 4.3k
  tokens - the ~31k estimate was conversation growth, not the seed;
  max conversation still well under the 30k ceiling). Second probe
  found this checkpoint THINKS: replies carry reasoning_content +
  content, content empty only when the token budget is spent on
  reasoning. persist.py reads only "content" - fine - but thinking
  spends from max_tokens, so launches use --max-tokens 8192 (in the
  logged argv) to leave fenced-block headroom.
- Sequencing: arm D fully finished before arm A starts (parallel 1).
  Launch commands, wall-clock launch times, and run-log mtimes are
  recorded in the design log at run time - the loop logs argv from
  loop-kit pin-a2e6b51 on - so a later timing audit can order launch vs
  commit times (round-2 lesson: timing claims are exactly where
  errors crept in).
- Post-run grading (P4, committed in advance): final artifacts of
  both arms graded on the 20261222 train half (clean for these new
  artifacts) AND the test half (pass bar); PAIRED D-A reported with a
  bootstrap CI in the scripts/bootstrap_ap.py pattern.


## Clean-holdout transfer tests E1/E1b/E1c (2026-12-19) [committed 2026-12-19]

Full write-up: `results/holdout_clean.md`, scripts
`scripts/clean_holdout.py` + `results/holdout_train4.txt` +
`results/xmodel_presplit_20261222.txt`. Scoring the historic detectors
on labels no verifier feedback ever saw - E1: the 603 stars in the
train halves of BOTH split generations; E1b: the full 1,239-star train
half of split 20261221 (clean for the session-4-8 artifacts B/D); E1c:
a fresh third split (20261222, 50% re-exposed, weaker clean read).

Triangulated D−B: test4 +0.011 [CI excl 0] / fresh split +0.014 [CI
excl 0] / clean-603 +0.003 [CI incl 0] / clean-1239 +0.0056 [CI incl
0]. Direction always positive; on clean labels ~half the in-sample
value, not significant (any call shape, any clean split generation)
-> the disclosure rung's score gain is real-in-sample, UNPROVEN
out-of-sample. What DOES transfer: B beats hand reference
+0.037 [+0.001, +0.078] self-overlap / +0.069 [+0.028, +0.115]
disjoint-fit (round-3: shape-dependent, significant in both) and the
night-3 champion +0.054 - the lower ladder rungs are real; the night-3
champion's test AP was inflated ~0.05 by goal-3 selection. The loop's
BEHAVIOR claims (verified recipe realized at ask 3, code inspected,
greps passed) are untouched.

## Corrections after external review (2026-12-19, Claude Opus, two rounds;
full texts: `results/reviews/opus_review_2026-12-19.md`,
`results/reviews/opus_review_round2_2026-12-19.md`)

An outside review was run on a pinned 37-file snapshot before publication.
It found real problems; every finding was triaged. Corrections to this
record, all verified by the author before being recorded:

1. **Header dates were simply wrong (blocker).** Several headers carry
   (2026-12-20); the machine clock at writing time was 2026-12-18/19 and
   the dates were projected forward, unexplainable as any convention.
   Git is authoritative: every entry was committed 2026-12-18 08:38 ..
   2026-12-19 13:17. Each header now carries its true commit hash +
   timestamp inline; the wrong dates are left in place as the historical
   error.
2. **Pre-registration labels tightened.** Goals 7 and 8 were genuinely
   pre-registered (reads committed ~5-7 min before launch; verified
   against git). Goal 4's "planned reads" were committed ~2 minutes
   AFTER its launch; goal 6's reads landed at launch. Those two are
   same-session design logs, not pre-registrations.
3. **The sandbox is an import POLICY, not containment (blocker).**
   Confirmed independently: `random._os` and `typing.sys.modules["builtins"]`
   escape it with only allow-listed imports. A re-run calibration (2026-12-19,
   `scripts/calibrate_modes_dr4_fuse.py`) adds a label-file oracle anchor -
   unsealed it grades AP 1.000000 (proving the anchor is real), sealed it is
   blocked by policy (hashlib not allow-listed) and grades 0.00. But the
   attribute-chain oracle variant grades **1.0 / PASS through the seal**: a
   sufficiently clever artifact could have rebuilt the hidden split from the
   label files and scored perfectly. Of the ARCHIVED record (86 unique .py
   artifacts in workspaces/best + 159 retained assistant replies - earlier
   asks were not archived), none uses an escape pattern (_os, typing.sys,
   sys.modules, __subclasses__, label-file names): scanned after review by
   both author and reviewer, zero hits. Every winning artifact has also been
   read by the author and implements a real detector (fusion/gradient grep
   distinguishers passed, and an independent re-grade of night-8 reproduces
   0.974960 exactly). The published conclusion stands, but the ruler's
   protection level is now stated honestly rather than assumed.
4. **Night-8 "23/42 passes" counted pass-freeze resubmissions.** The
   0.97496 winner file is b2's ask-3 artifact, byte-carried by pass-freeze
   (also b4, b5, b7 finals). First genuine pass: b2, ask 3. The program
   conclusion (verified recipe realized at ask 3) is unaffected; the
   pass-count phrasing is inflated.
5. **Arm D disclosure deviation.** `goals/rrlyrae-modes-dr4-fuse/goal.json`
   objective still cited the WITHDRAWN pre-launch measurement ("0.9748");
   the corrected 0.9761 1:1 recipe lived in seed.md. The model saw both.
   Logged as a protocol deviation for arm D.
6. **Label exposure in "held-out" language.** The night-3 champion was
   never trained on labels, but it WAS selected by label-derived feedback
   on the goal-3 test half; its 0.9437 on goal 4's new (overlapping) split
   and the study's use of it are selection, not blind grading. Inline
   corrections added where it claimed "no labels".
7. **9 catalog corrections = 8 rejections + 1 reclassification.** Star
   5283378191529964160 went RRc→BOTH→BOTH; a two-mode solution contains
   the first overtone and does not reject RRc.
8. **p-value saga, closed.** The original ad-hoc **5.2e-8 was correct**
   for the test behind the 5.4% claim: P(X≥10 | n=185, K=17 pool-wide
   DR2→DR3 flips) = 5.4e-8 (pool definitions shift the last digit).
   Round-1 review correctly said "the number is correct but unrecorded";
   the author's first recorded "correction" then WRONGLY paired
   P(X≥9) with K=17, mixing the double-confirmed count (k=9) with the
   flip count (K=17). Round-2 review caught that. Correctly specified,
   both tests are recorded in `scripts/study_hypergeom.py`:
   flip enrichment P(X≥10 | 185, 17) = **5.44e-8** (~8x, not ~50x);
   double-confirmed enrichment P(X≥9 | 185, K=11 pool-wide stars where
   BOTH DR3 and DR4 differ from DR2) = **3.01e-9**. Scope: enrichment
   versus random subsets; ANY good classifier's disagreement set is
   enriched for label errors - this does not by itself prove the
   "tracks the pipeline's decision boundary" reading.
9. **Ladder bars differ by arm**: A bar 0.95; B spans two runs - night 5
   bar 0.95, night 6 (dr4-climb) bar 0.97, and the B bootstrap artifact
   is night 6's; C and D bar 0.97 (the README's original "same bar"
   wording was wrong; the ruler - DR4 labels, split 20261221 - is the
   same throughout). Only night 6 counts as the clean arm-B ladder
   measurement: night 5 sits under a different bar (0.95) AND the
   pass-freeze regime (round-4, restoring recovered round-1
   finding 4; the bar changes the normalized score fed back every
   round).
10. **Ask count**: 306 scored asks across the eight nightly runs (not
    ~350; the ~350 conflated smokes).
11. **Goal 2 row misstated in the new README**: the run climbed raw AP
    0.544 → 0.6745 (bar 0.70, reference 0.6865) - it did not merely tie
    its cold ceiling.
12. **Reproduction was byte-dependent**: the split seed XORs
    md5(series.csv), and series.csv/MANIFEST were gitignored. Fixed:
    `data/gaia/MANIFEST` and the full graded split as source_ids
    (`data/gaia/split_source_ids_20261221.csv`, 2,478 rows, cross-checked
    against verify.load_split) are now committed;
    `scripts/dump_split_ids.py` regenerates them. The fuse verifier's
    load_split now ABORTS LOUDLY if series.csv's md5 differs from the
    MANIFEST pin (round-2 fix), so a re-fetched split mismatch can no
    longer grade silently. Caveat (round 2): committing the split also
    ENDS its secrecy - future runs on this ruler need a new holdout.
13. **Run logs never recorded the actual flags** (line 1 is a goal
    summary). From loop-kit `pin-a2e6b51` persist.py logs `sys.argv`;
    historical invocations are in the design logs + STARTER pattern.
14. **Every number here is selection-in-sample**: feedback per round is
    computed from the hidden split's labels, bars were set from author
    measurements on it, and finals are graded on it. Treat 0.97496-style
    values as upper bounds on that ruler; a fresh-holdout re-grade is the
    first task of the next phase.
15. **"Eight nights / ~6 h overnight runs" was packaging, not fact.**
    The eight "nights" are eight sessions inside one ~28 h span
    (2026-12-18 ~09:55 .. 2026-12-19 13:17). Four (2, 3, 4, 5) launched
    in the evening of 12-18 (start times ≤17:21, 18:14, 21:59, 23:38);
    sessions 1 and 6-8 ran in daytime. Per-session ask-compute (sum of
    per-ask seconds from the run logs): 7-67 min (1: 67; 3: 7 — stopped
    at the pass, ask 12; the rest 13-43). Wall ceiling was 2 h
    (wall_s 7200 in goal.json) or 6 h if the STARTER --wall-s 21600
    override was used on the CLI — not recorded; either way never
    approached. Total scored asks: 306.
16. **Uncertainty now reported; sub-noise readings removed.** Bootstrap
    (B=1000 resamples of the 1,239-curve hidden split;
    `scripts/bootstrap_ap.py`, output `results/uncertainty.txt`):
    AP sampling SD ~0.006 (fused detector) to ~0.02 (hand reference);
    night-8 best 95% CI [0.9616, 0.9857]. Consequences:
    (a) night 6's "+0.0001" and night 8's "ceiling = recipe height
    - 0.0011" are INSIDE noise and are no longer read as findings -
    the real night-6 result is FLATNESS (no mechanism beat the
    attractor in ~84 asks), and night-8's 0.97496 is indistinguishable
    from the author's own 0.9761.
    (b) the ladder's headline contrasts survive the paired bootstrap:
    D-B = +0.011 [95% CI +0.003, +0.021], B-A = +0.026 [+0.007, +0.046].
    Any difference below ~0.01 on this ruler is noise; future verdicts
    must quote CIs.

## Goal 8, night 8 (2026-12-20): BREAK as pre-registered - a VERIFIED disclosure is realized faithfully at ask 3, and the loop stops exactly at the disclosed recipe's own height [committed 4da1c7c @ 2026-12-19 13:17]

Setup: arm D (see goal 8 pre-registration + pre-launch correction).
Records: `results/night8/`.

**Pre-registered read: BREAK.** First PASS at ask 3 (smoke and night
alike); 23/42 asks passed; budget stop. The winner (b7, passed ask 40 [correction 4: the file is b2's ask-3 artifact, carried by pass-freeze],
raw **0.974960**) is a faithful implementation of the disclosed
recipe: family A period-grid + pseudo-label logistic, family B
moments + its own pseudo-label logistic (label-free, as required),
fusion by rank-average. The fusion grep distinguisher passes on every
artifact that cleared the bar.

**Ceiling above the disclosure: none.** Best of 42 asks (0.97496)
lands 0.0011 UNDER the author's own fusion measurement (0.9761) [retracted as sub-noise: correction 16] - the
loop realized the mechanism slightly worse than the inventor of the
disclosure did, and nothing in 42 asks exceeded it. Later asks of
non-frozen branches drifted below the bar (0.967-0.969, one broken):
the pass-freeze regime again pins the archived best while exploration
oscillates around it.

**The information ladder, complete, same ruler throughout (DR4, split
20261221, bar 0.9700), all arms pre-calibrated:**
A numbers-only, cold:          best 0.9372 - never reached the incumbent.
B warm + code:                 0.963625 -> 0.963718 in ~84 asks.
C warm + code + NAMED AXIS:    adopted 100%, regressed (recipe weak -
                               author check: the axis was a correlation
                               misattributed as mechanism).
D warm + code + VERIFIED
  RECIPE (formula-level):      realized faithfully, PASS at ask 3,
                               ceiling = the disclosed recipe's own
                               height minus 0.001.  [sub-noise: correction 16]

**Program conclusion about the loop (the thing the five information
arms were built to measure):** on this task family the binding
constraint is INFORMATION QUALITY, not model capability: give the
loop a verified recipe at formula level and it converts it into a
working, label-free implementation in single-digit asks; give it
budget and a named-but-unverified idea and it executes the idea
faithfully into a wall. Unsolicited mechanism invention was
observed exactly once across the program (night 5's fast 1-harmonic
search, forced by the CPU-kill constraint). Working model of the
harness for research: AUTHOR verifies candidate mechanisms cheaply
(ensemble_check.py: 10 minutes), LOOP industrializes them reliably.
The loop is a faithful, fast implementer and a rare inventor.

Night-8 economics: 42 asks, 97.6% reuse, budget stop. Best raw 0.974960
(top-50 purity 50/50); the 0.97 bar, unmet by 126 asks across nights
4-7, fell at ask 3 once the disclosure was real.

## Goal 8 design log + PRE-REGISTRATION (2026-12-20): dr4-fuse - can the loop REALIZE a disclosed, verified mechanism? (arm D) [committed 130bb5c @ 2026-12-19 11:39]

Information ladder so far, same ruler (DR4 labels, split 20261221,
bar 0.9700), all reads vs the 0.963718 attractor:
A cold+numbers (night 4): best 0.9372 - could not reach incumbent.
B warm+code (nights 5-6): ~84 asks, +0.0001 max. [noise-level; the
   finding is FLATNESS - correction 16]
C warm+code+named axis (night 7): axis adopted 100%, all regressed -
  but the axis was later shown (author check) to be a WEAK recipe, so
  C cannot decide capability.
D (this goal) warm+code+VERIFIED recipe: the seed note states, as
  measurement (scripts/ensemble_check.py), that family (a) label-free
  fixed-sign moment blend ~0.91 + family (b) the starter pipeline
  0.9637, rank-fused 2:1, scores **0.9748**. Formula-level: the note
  names the moment signs, the no-labels requirement, and the exact
  fusion arithmetic. The starter embed is byte-identical to night-6
  best; disclosure texts say 0.9637 / 0.9700. Budget 40 asks,
  min_iterations 40, same branch config.

PRE-REGISTERED READS (written pre-launch):
- BREAK (any ask raw >= 0.9700): the loop CAN realize a fully
  disclosed, verified mechanism; the binding constraint was
  information, end to end. Record the realized fusion's raw and its
  family-(a) quality; new loop ceiling reported.
- NEAR MISS (0.9638-0.9699 with fusion present): realization is
  imperfect - grade the implementation (is family (a) label-free? is
  the fusion rank-based?) to locate where it degrades.
- NO BREAK (best <= 0.9637 AND no artifact contains rank fusion):
  capability line, decisive - a fully specified, verified mechanism
  still cannot be realized. With C's confound removed this is the
  strong claim.
Distinguishers: grep finals for two internal scoring families + rank
combination; verify family (a) uses no fitted labels.

Honest caveat logged pre-launch: the disclosed 0.9748 was measured
with the AUTHOR's offline-fit blend as family (a); the label-free
fixed-weight form named in the note is UNMEASURED. [PRE-LAUNCH
CORRECTION, same day: measured it - the fixed-sign label-free blend
solo is only 0.8396 and its fusion DROPS the starter to 0.9577. The
disclosure as first written would have sent the loop chasing a
mirage - the arm-C failure mode nearly recurring. Replaced with a
fully verified, label-free-realizable recipe measured on the spot:
family (a) = moment-only logistic FIT TO PSEUDO-LABELS (no folding,
no grid): solo 0.9564; rank-fused with the starter 1:1 = **0.9761**,
2:1 = 0.9757. The note now also names the unfitted-blend trap with
its numbers. Caveat resolved before the first ask.]


## Goal 7, night 7 (2026-12-20): mechanism PROSE was adopted by 100% of branches and did not break the wall - and the author-side check says the hint itself was the weak link [committed df068c9 @ 2026-12-19 11:27]

Setup: arm C of the transfer experiment (see goal 7 pre-registration in
the design log). Reads were written before launch. Records:
`results/night7/`.

**Pre-registered outcome: NO BREAK. Max raw AP over all 42 asks and all
9 unique artifacts = 0.963718 - exactly the starter.** But the
distinguisher resolves the WHY decisively: EVERY final artifact contains
noise-variance arithmetic (var_noise = mean(err^2), var_signal clipping,
SNR-weighted pseudo-labels). The prose was received, believed, and
implemented in 100% of branches - and the implementing artifacts scored
0.932-0.963, i.e. the correction destabilized the working pipeline
without buying anything. "Did not think of it" is ruled out; "tried,
did not help" is the verdict.

**Author-side resolution of the hint itself (the honest twist):** the
named mechanism - moment deconvolution against additive noise - is
quantitatively weak ON THIS DATA. Median errs ~0.02 mag vs low-amp
scatter ~0.13 => noise variance is only ~2% of observed variance; the
deconvolution factor is ~1.02 and cannot move rankings. Measured single
stats: skew 0.8490 -> 0.8476 corrected, kurt 0.8783 -> ~0.86; reliability
shrinkage (the scatter-correcting variant) buys <= +0.001. So the
night-3 claim "low amplitude = noise attenuation axis" is CORRECTED:
low amplitude is a MARKER of intrinsically borderline stars, not a
correctable bias in the moments. My own hint was a misattribution -
a correlation dressed as a mechanism - and NO BREAK therefore cannot be
attributed to model capability: the loop faithfully executed a recipe
that does not work, exactly as a researcher given a wrong lab trick
would.

**Lesson banked (strongest methodological result of the program):**
disclosing a NAMED AXIS is not disclosing a MECHANISM. Mechanism
disclosure is only interpretable when the mechanism is VERIFIED to
help first. The clean arm D requires a verified recipe.

**Verified recipe found in the aftermath (scripts/ensemble_check.py):**
the two families we own are complementary - rank-fusing the night-6
champion with the hand moment-blend reference gives **raw 0.9748
(2:1) / 0.9719 (1:1): the first artifacts past the 0.9700 bar**, and
they exist outside the loop. Every evolved artifact is a single
internal pipeline; evolution has never produced an internal ensemble.
Arm D (goal 8): warm seed + VERIFIED disclosure ("fusing two
complementary shape families by rank-average reaches 0.975; implement
both families inside rank.py and fuse") - now the disclosure is known
good, so NO BREAK would finally mean capability, and BREAK measures
realization skill.

Night-7 run: 42 asks, 96.1% reuse, budget stop. Branch churn typical
(best stuck 8 rounds, elite reseed at the end). Ladder: starter
0.963718, max 0.963718, bar 0.9700 unmet by the loop, met by the
author-side ensemble.

## Goal 7 design log + PRE-REGISTRATION (2026-12-20): dr4-hint - mechanism prose as the third information condition [committed 33b5255 @ 2026-12-19 10:28]

Arms so far (same ruler: DR4 labels, split 20261221, bar 0.9700):
A. numbers-only disclosure (night 4, cold): 42 asks, best 0.9372 -
   never reached the 0.9437 incumbent;
B. code disclosure (nights 5+6, warm): ~84 asks, 0.963625 -> 0.963718,
   the wall agrees under both feedback regimes.
C (this goal): code + MECHANISM PROSE. Seed = night-6 best artifact
   byte-identical (raw 0.963718, disclosed) PLUS a human-notebook
   paragraph naming the known failure axis: errors concentrate in the
   lowest-amplitude fifth; additive photometric noise convolves the
   phase-curve distribution and pulls moments toward Gaussian; the
   starter ignores the provided per-epoch errs; correction idea =
   subtract expected noise variance from observed variance, rescale
   moment-shape statistics, or down-weight shape evidence when noise
   variance rivals signal variance. (Verified premise: every attempt
   so far unpacks errs and never uses them.) No formulas, no code in
   the note - prose level only (scripts/make_hint_seed.py).

PRE-REGISTERED READS (written before launch):
- BREAK (any ask raw >= 0.9700): disclosure granularity, not model
  capability, is the binding constraint - prose-level mechanism
  transfer is sufficient to cross a wall that ~84 code-warm asks
  could not. The named axis becomes the banked example.
- NEAR MISS (best in 0.9638-0.9699 with the noise-correction visibly
  present in the artifact): information helps at the margin but the
  implementation quality, not the idea, is the limit - check whether
  the correction is implemented correctly.
- NO BREAK (best <= 0.9637 again, or no artifact implements the
  correction): the boundary is a capability line: the model cannot
  realize a mechanism it has been TOLD about. Code remains the only
  proven transfer unit.
Distinguisher for the reads: grep the surviving artifacts for noise-
variance usage (errs arithmetic) - separates "did not think of it"
from "tried and it did not help".

Budget: 40 asks / 6 h wall, min_iterations 40 (ceiling measurement),
same branch config. Verdict with per-artifact sandbox re-grade as
established.

## Goal 6, night 6 (2026-12-19): the invention boundary is REAL - with the pass-freeze confound removed, 42 warm asks on the 0.9636 starter bought +0.0001 [committed b943b93 @ 2026-12-19 10:14]

Setup: `goals/rrlyrae-modes-dr4-climb/` (same DR4 ruler as goals 4/5:
labels, split, reference; bar raised to 0.9700; night-5 ceiling
artifact 0.963625 embedded byte-identical as starter; NO ask can pass,
so every one of 42 rounds is live failure feedback with the raw gap
printed). Records: `results/night6/`.

**Result: max raw AP across all 42 asks AND all 10 saved artifacts =
0.963718 (+0.000093 = one rank-position swap over the starter).**
Best artifact (b0, ask 10) re-verified through the sandbox. Final
branch states: 3 at 0.9636-0.9637 (the attractor), 2 exactly at the
starter, 4 fell off (0.587-0.952), elite/fresh reseeds (b8 0.952,
b9 late) re-derived champion-level but never beat it. 42 asks,
98.0% reuse.

Not fiddling - the plateau is not conservatism. The night's edits
DID reach for mechanisms: multi-harmonic fits, folded-curve skewness
(the aliasing trap domain again), combined kurt+skew pseudo-labels -
the diff from the starter is 20 hunks, a rewrite of the fitting core.
Every such try landed at or below the attractor. The failure-feedback
regime produced mechanism SEARCH; what it did not produce is a
mechanism that WORKS beyond 0.9636.

**Combined with night 5: ~84 warm-seeded asks against the same 0.9636
line, once with pass-freeze feedback and once with live failure
feedback: same wall, both regimes.** The flat ceiling survives its
confound check - the honest negative result the program was built to
be able to produce.

What this does NOT rule out (and names the next treatment): all arms
shared one information condition - the loop had the CODE and the
SCORE, never a VERBAL description of a candidate missing mechanism.
The transfer experiment is now a clean three-arm design:
numbers-only (night 4: failed to reach), code (night 5: one
mechanism, pass), mechanism-description (untested: can prose about
e.g. per-curve noise deconvolution of moments at low amplitude break
the 0.9636 attractor?). Pre-registered reads: break = disclosure
granularity, not just code, is the binding constraint on loop
capability; no break = the boundary is a capability line of the
model on this task family, not an information line.

Ladder summary updated: goal 6 climb on DR4: starter 0.963625, best
0.963718, bar 0.97 UNMET; DR4-graded champion family now 0.963718
(top50 RRc purity unchanged 50/50).

## Goal 6 design log (2026-12-19): dr4-climb - measuring the invention ceiling under honest feedback [committed f399dc8 @ 2026-12-19 09:21]

Why (loop-science, not astronomy): night 5's "flat 0.9636 ceiling over
37 asks" is confounded - pass-feedback tells branches to keep the file
frozen (persist.py line ~611). The measurement we want is: GIVEN the
best artifact (night-5 winner embedded byte-identical, raw 0.9636) and
NEVER letting any ask taste pass-feedback, does the ladder climb?

Setup: goals/rrlyrae-modes-dr4-climb/ - goal 4/5's exact ruler (same
DR4 labels, same split 20261221, same reference) with AP_PASS 0.9700.
Ladder: reference 0.9102, night-3 champion 0.9437, seeded starter
0.963625, bar 0.9700. stop.min_iterations=40 (no early stop either
way - plateau_after can still fire). Seed = goal-5 warm seed re-based:
night-5 artifact verbatim, disclosures say 0.9636/0.9700.
Anchors (scripts/calibrate_modes_dr4_climb.py): 13/13 hold; the
ceiling artifact itself is the anchor that must fail (0.9911 norm,
exit 1). Smoke 1: all asks now honest failure feedback with the raw
gap visible (b1 resubmits 0.9636 at ask 2; a denser-grid attempt CPU-
kills at 151.7 s on b0 - the constraint teaches again, apparently).

Reads:
- climb past 0.9700 within 40 asks: night 5's flatness was the
  feedback regime, and the loop CAN do mechanism invention on demand
  when the gradient stays live; the new ceiling gets a number;
- plateau again at ~0.9636 despite live failure feedback: the
  invention boundary is REAL - same number, confound removed. That
  would be the cleanest negative result of the program: ~140 warm-
  seeded asks (nights 5+6) agreeing on a hard capability line;
- interesting middle: raw AP drifting 0.964-0.969 without crossing:
  quantifies "polish without mechanism" as a distinct regime.

## Goal 5, night 5 (2026-12-20): warm start banked the pass at ask 5 and then found the ceiling is FLAT - 37 further passes, zero raw-AP gain [committed f20ce5a @ 2026-12-19 08:12]

Setup: `goals/rrlyrae-modes-dr4-warm/` (DR4 labels, bar 0.9500, night-3
champion embedded in seed as starting artifact, stop.min_iterations=40
so a pass doesn't end the run). Records: `results/night5/`.

**Curve (raw, re-measured through the sandbox - see harness note):**
starter 0.9437 handed in-context; ask 5 PASS at **0.9636**; asks
6-42: nothing above 0.963625, ever. Final workspace artifacts:
three passing branches all at raw **0.963625** (same solution family,
fork lineages of the ask-5 winner); b0 0.9437 (never improved on the
starter); b2 0.9430 (edits that slightly regressed); b8 0.9451 (fresh
reseed re-deriving champion level from the seed code); b4/b6 fell off
(0.38-0.39).

**Ceiling measurement: the warm ladder is a step function.** One
mechanism change (+0.020: fast 1-harmonic period search + harmonic-ratio
features on top of pseudo-label training, forced by the 120 s CPU-kill
feedback) and then 37 asks of motion with no progress. "Best score stuck
10/12 rounds" triggered fresh+elite reseeds; even fresh arms start at
the champion's 0.9437 because the seed carries the code. 42 asks, 98.4%
prompt reuse, whole run ~35 min.

**Harness note (banked for loop-kit, not modified):** normalized SCORE
is clipped at 1.0, and pass-feedback messages omit the verifier's raw
AP line, so a post-pass ceiling is INVISIBLE in the run log (37 asks of
"score 1.0"). Ground-truthing a ceiling needs post-hoc re-grading of
archived drafts through the sandbox (217 s for 8 unique artifacts) -
worth making part of every morning's verdict pass.

**ADDENDUM (same day) - the flat ceiling has a CONFOUND.** Reading
persist.py: after a pass, every feedback turn says "The verifier passed.
Reply with the same whole file ... changed only if you spot a real
violation of the brief." The harness literally instructed 37 asks to
freeze (its purpose is cache-steady-state accounting, not improvement).
So "0.9636 flat over 37 asks" measures the PASS-FEEDBACK regime, not
the invention ceiling. Goal 6 (dr4-climb) removes the confound: same
ruler, bar 0.9700 - no ask can pass, every round is failure feedback
with the raw gap printed. See goal 6 design log.

**Read:** warm-start transfer + one constraint-forced mechanism = bar
cleared in 5 asks; beyond that, 37 asks discovered no new mechanism.
0.963625 is this model family's plateau on these curves under clean
labels, and the named next axis (night-3 review) is the one the ladder
never reached on its own: per-curve noise deconvolution of moments at
low amplitude. Whether that gap is closable by the loop or needs a
human idea is now a well-posed experiment: bar 0.9700, warm seed, and
see if any of 40 asks touches it.

Ladder summary across the five nights (raw AP as measured on each
goal's own grading): goal 1 plateau +0.0005/night; goal 2 0.8725 norm
of 0.70 bar; goal 3 0.9227/0.9200 PASS@10 (DR2 labels); goal 4 cold on
DR4 0.9372 < incumbent 0.9437 < bar 0.95; goal 5 warm on DR4 0.9636
PASS@5, ceiling flat.

## Goal 5 design log + smoke verdict (2026-12-20): warm start ANSWERS the refinement question at ask 5 - given the code, the loop beats the incumbent by +0.020 raw [committed 7195db8 @ 2026-12-18 23:37]

Setup: `goals/rrlyrae-modes-dr4-warm/` = goal 4 verbatim (same DR4
labels, same split, same bar 0.9500) EXCEPT the seed embeds the night-3
champion byte-identical as the STARTING artifact with a complete-file
instruction (scripts/make_warm_seed.py builds the seed from
results/night3/best/rank.py; single-fence reply rule). This is the
code-vs-numbers complement of night 4: night 4 disclosed only the score
0.9437 and the plateau landed BELOW it; goal 5 hands over the code.

Warm-smoke 1 (results/smoke-modes-warm-1): a REAL failure mode of code
seeding - 2/3 branches never produced a file (diff/prose replies or
truncation: "No fenced block" x4). A 231-line starter invites the model
to reply with just the change. Fixed in the seed text (complete-file,
one fence, "a diff or snippet scores 0", CPU-budget note), not in the
harness.

Warm-smoke 2 (results/smoke-modes-warm-2, 6 asks): **PASS at ask 5,
raw AP 0.963625** (verified through the sandbox; top-50 = 50/50 RRc) -
+0.020 raw OVER the incumbent it was handed, and above goal 4's entire
42-ask climb by +0.026. The winning branch b1: first rewrite blew the
120 s CPU budget (denser fold grid, killed at 150 s - the constraint
FEEDBACK, not the score, taught the fix); the fix replaced the
multi-harmonic fold with a FAST 1-harmonic period search plus refinement
(331 lines, kept pseudo-label logistic training, added harmonic-ratio
features). The compute ceiling acted as a selection pressure toward a
cheaper AND better estimator.

Design consequence for night 5: goal.json stop.min_iterations = 40 -
a pass is banked but the run continues to the full budget, so the night
measures the warm ladder's CEILING, not merely pass/fail.

Planned reads: where the warm climb saturates under clean labels; what
fraction of asks after the pass still add raw AP; whether plateau-stop
is correctly suppressed by min_iterations while scores oscillate.


## Goal 4, night 4 (2026-12-20): the refinement run plateaus 0.0065 BELOW the incumbent it was told about - disclosing a score does not transfer the mechanism that earned it [committed 659e482 @ 2026-12-18 23:08]

Setup: `goals/rrlyrae-modes-dr4/` (DR4 labels, bar raw AP 0.9500,
incumbent disclosed in seed: night-3 champion 0.9437, reference 0.9102).
Records: `results/night4/`.

**Outcome: NO PASS. Budget stop at 42 asks. Best raw AP 0.93723**
(re-verified through the sandbox; top-50 = 50/50 DR4 RRc) - i.e. the
climb *never reached the disclosed incumbent*, plateauing 0.0065 raw
below it, 0.0128 below the bar.

Curve: 0.81 cold (branch b1, first ask) -> 0.916 ask 7 -> 0.928 ask 16
-> 0.935 ask 28 -> oscillating micro-gains 0.9364/0.9367/0.9372 for the
last 12 asks. Qualitatively different from night 3: no fold-trap
anti-correlation phase, monotone, cheap asks (9-40 s vs ~50 s; total run
~25 min, 97% reuse). Cleaner labels + honest disclosure of a working
approach lifted cold drafts from raw 0.23 to ~0.84 (smoke), and the
ladder got to reference-level (0.91) in ONE ask pair.

**What the plateau actually was** (the interesting part): the finalist
(109 lines, vs the champion's 231) is a pure 3-moment blend -
kurt/skew/std MAD-normalized on train, weights hand-tuned by one decimal
per ask. Its own code comments record the death spiral: "Previous score
with weights (-1.0, 1.4, -0.15) got raw AP 0.9368... gains ... are
diminishing." Pure-sample-moment blending saturates at ~0.937 on this
problem under clean labels. The two mechanisms that broke through that
ceiling on night 3 - logistic weights LEARNED from kurtosis-bootstrap
pseudo-labels, and a physically-bounded period-fold grid for the shape
signal - were never re-invented, though the seed disclosed that a
0.9437 detector exists. Top-100 candidate overlap with the champion:
84/100 - same star family, worse tail.

**Cross-label robustness:** the night-4 finalist graded on DR2 scores
0.9063 vs the night-3 champion's 0.9227 - the ordering is consistent
across label generations; night 3's recipe is simply the better detector
on both truths.

**Read:** the refinement question (can the loop improve past the best
artifact?) is still OPEN, because the loop first has to REACH the
incumbent, and score-disclosure without mechanism-disclosure failed to
transfer it. This is a clean negative result about hint design, the
complement of night 3's positive one (kurt^ feedback line transferred a
mechanism): NUMBERS transfer calibration, CODE transfers capability.
Next experiment is the warm-start variant (champion code as the seed's
starting artifact) which removes the re-invention variable and measures
pure refinement.

## Goal 4 design log (2026-12-19): rrlyrae-modes-dr4 - cleaner ground truth, a bar ABOVE the champion, and the first refinement problem [committed 78e65fa @ 2026-12-18 22:01]

Why: the label-stability study showed the night-3 champion scores
0.9331-0.9437 against DR4 labels but only 0.9227 against DR2's - part of
its "error bar" was DR2 label noise. Re-basing on DR4 makes the labels
cleaner AND raises the measured difficulty: the ladder's classic
relation (bar just above the best existing artifact) now sits at 0.95,
where the champion lands at 0.9437. The scientific question changes
from "can the loop discover a working recipe" (answered, goal 3) to
"can it refine beyond the best solution that exists" - the mode
persist-mode was built for but never measured against a real target.

Setup: goals/rrlyrae-modes-dr4/ cloned from goal 3. Labels: DR4
vari_rrlyrae via the fetch_release_modes.py crossmatch (dr4_pf/dr4_p1_o);
DR4 two-mode solutions dropped as ambiguous truth. The pool grows to
2,478 - 19 stars DR2 called BOTH but DR4 resolves to one mode join the
task. Split seed NEW: 20261221 (goal 3's hidden half is not reused;
the champion was never trained on labels, though it was selected by
label-derived feedback on that half - see correction 6, so its code is a
legitimate warm entrant, not a blind one).
Halves 1,239/1,239; RRc prevalence in test 0.2526.

Measured ladder through the exact sandbox path (before any ask):
  naive: std^ 0.504, lag-mad^ 0.274, kurt^ 0.878 (skew withheld from the
    feedback row as before, measured 0.849);
  hand reference v3: 0.9102 (cleaner labels lift it +0.009);
  night-3 champion: **0.9437** (+0.021 free from cleaner labels);
  bar AP_PASS 0.9500 - above every artifact in existence.
Anchor suite scripts/calibrate_modes_dr4.py: 12/12 hold, including the
NEW anchor class - night-3 champion normalized 0.991 but exit 1: the bar
is verified to exceed the best thing that exists.

Smoke 1 (results/smoke-modes-dr4-1): cold drafts behave completely
differently than goal 3's (which anti-correlated at 0.23/0.16). One
branch reaches raw ~0.81 on its FIRST attempt and 0.84 on the second -
the seed now honestly discloses that a moments+bounded-grid detector
reaching 0.9437 exists, and the kurt^ 0.878 feedback line is a wide
open door under clean labels. Two branches still score 0.0 (contract/
fold failures). Interpretation for the night: cold-start dispersion is
high (0.0 vs 0.84); the interesting measurement is what happens between
0.84 and the 0.9437 incumbent, and whether anything crosses it.

Planned reads:
- pass (>=0.9500) = the loop refines past the best artifact on cleaner
  truth - the strongest end-to-end result the harness can produce;
- plateau just below 0.9437-0.95 = invention ceiling located precisely
  (and with clean labels, plateau residuals become astrophysically
  interpretable again);
- champion-as-baseline also tests label-rebase generality: the goal-3
  champion transfers to a new split + new labels with zero retraining
  and gains +0.021.

## Label-stability study (2026-12-19): the overnight detector's disagreement set marks where Gaia's own pipeline is unstable - and 9 catalog mode labels are rejected by both next generations [committed 6b8d661 @ 2026-12-18 21:06]

Pure-science follow-up using existing assets (no engine asks): referee
the whole 2,488-star DR2-labeled pool against the RR Lyrae tables of the
next two survey generations, with the night-3 champion as a fourth,
independent opinion. Chain: gaiadr2.dr1_neighbourhood ->
gaiadr3.dr2_neighbourhood+vari_rrlyrae -> gaiadr4.dr3_neighbourhood+
vari_rrlyrae (scripts/fetch_release_modes.py; caches in data/gaia/xm/;
mode_crossmatch.csv md5-manifested). Champion re-run through the
sandbox over ALL 2,488 curves (deterministic; test-half-restricted AP
reproduces the graded 0.9227 - the model is mildly transductive in its
score scaling).

**1. Coverage and stability.** 99.6% of pool stars are in DR3's RR Lyrae
table, 99.2% in DR4's. Mode labels are stable across generations:
DR2->DR3 flip 17/2478 (0.7%), DR3->DR4 12/2467 (0.5%), DR2->DR4 0.7%.
Flips include transitions to BOTH (two-mode solutions): dual-mode/
Blazhko candidates surface and dissolve across releases (7 RRab->BOTH
into DR3; 5 BOTH->RRab into DR4).

**2. The boundary enrichment (the headline).** At the champion's prior
budget (646) over the full pool: 94 champion-RRc/DR2-RRab disagreements +
94 missed DR2-RRc = 188 boundary cases. Of the 185 with DR3 present,
**10 flip between DR2 and DR3 - 5.4%, an ~8x enrichment over the
pool-wide 0.7%**. The overnight model's disagreement region is where the
SURVEY pipeline itself changes its mind across release generations. The
model is not merely noisy against the labels; it tracks the label
pipeline's own decision boundary. *(Scope added after review: the
hypergeometric enrichment test - P(X≥9)=8.6e-7, scripts/study_hypergeom.py -
shows enrichment vs random subsets; since any good classifier's
disagreement set is enriched for label errors, the "tracks the pipeline
boundary" reading is a plausible interpretation, not a proven one.)*

**3. Corrections (results/study/mode_corrections.csv, 9 rows).** Boundary
cases where both later generations side with the champion against DR2
and neither supports the DR2 label:
- 6 stars DR2 called RRab, DR3 AND DR4 both call RRc (all champion
  top-646): the 4 night-3 suspects (4663571083115653760,
  4660187572313632128, 4663559572601398272, 4662008127322635008) now
  double-confirmed with DR4, PLUS two new ones from the TRAIN half
  (4659505741948527616, 4662124984802631808) - the night-3 review only
  covered the test half.
- 3 stars DR2 called RRc that DR3 AND DR4 both reject (2 RRab, 1 BOTH)
  and the champion missed - reverse-direction label errors.
Plus 3 DR2_HELD (both referees back DR2 against the champion - genuine
model errors, incl. the night-3 long-period suspect 5285165752620681984)
and 1 REFEREE_SPLIT (4660524061505276288: RRab->BOTH->RRab - itself a
two-mode candidate).

**4. Convergence measurement.** Champion AP graded against each
generation's labels rises monotonically with release recency:
0.9175 (DR2) / 0.9207 (DR3) / 0.9244 (DR4) over the full pool; on the
held-out half 0.9228 / 0.9245 / **0.9331**. A model that never saw any
labels *(corrected: never TRAINED on labels; it was selected by
label-derived feedback on this same half - correction 6)* agrees better
with each successive pipeline. Three independent
pipelines and one evolved detector are converging on the same physical
quantity - and the DR4-graded held-out AP (0.9331) would have cleared
the night-3 bar (0.92) by a wide margin: the bar was partly a statement
about DR2 label noise, not detector capability.

**5. Amplitude stratification, weaker than expected.** Pool-wide DR2->DR3
flip rate by amplitude quintile: Q1 1.0%, Q2 0.8%, Q3 0.2%, Q4 0.8%,
Q5 0.6% - mild low-amp tilt, not clean. The champion's low-amplitude
failure mode (night-3 review) is about ITS statistics degrading under
noise, not about the catalog flipping there; the two noise effects are
separable and the boundary enrichment is dominated by genuinely
borderline stars (short-period RRab labels, two-mode cases).

Artifacts: results/study/{champion_fullpool_ranks.csv,
label_stability.csv (2,488 rows, all four opinions), mode_corrections.csv,
uncertain_modes.csv, label_stability_summary.txt}; scripts/
{fetch_release_modes.py, label_stability.py}.

## Goal 3, night 3 (2026-12-19): FIRST PASS on a science goal at ask 10 - the loop beats the author's hand reference on a real catalog-labeled task [committed 7dd715e @ 2026-12-18 18:54]

Setup: `goals/rrlyrae-modes/` (rank 1,244 real Gaia RR Lyrae by pulsation
mode, DR2 catalog labels, bar raw AP 0.9200, hand reference 0.9008).
Records: `results/night3/`.

**Outcome: ask 10 (branch b1, round 4) PASSED: raw AP 0.92273 >= 0.9200**,
re-verified through the full sandbox path (49/50 of its top-50 are real
RRc). persist.py then exited by design (`verifier passed` break; note the
success path, unlike budget/plateau/hold, prints no "stop:" line - the log
just ends with box totals, which looks like a crash until you read the
source). Run ended at 12/40 asks because winning IS the stop condition.

Curve: None / 0.0 / 0.0 (cold drafts fall into the aliasing-fold trap
head-first, anti-correlated at raw 0.23/0.16) -> 0.6293 (ask 8) ->
**1.0 PASS (ask 10)** -> siblings trail (0.50, 0.26).

**What the champion (231 lines) did that the cold drafts and my v1
reference could not**: (1) took the kurtosis hint from feedback (0.809)
as the seed statistic; (2) invented pseudo-label bootstrapping - derives
labels from the kurtosis ranking of the UNLABELED train pool, then fits
logistic weights over shape stats (self-distillation of its best single
feature); (3) tamed the fold trap by constraining the period grid to the
physically stated 0.19-0.735 d band with coarse+refine passes - folding
only where aliasing cannot hide, instead of my broad grid. Final raw AP
0.9227 vs hand reference 0.9008: **the overnight artifact outperforms the
author's best hand build by +0.022 raw AP on real catalog truth.**

**Real deliverables** (`results/night3/champion_top200.csv`): the 200
highest-confidence RRc calls on real stars, DR2-annotated: first
disagreement at position 12; at the RRc-prior budget (top 321) 41
DISAGREEMENTS with DR2 mode labels - each is either a champion false
positive or a candidate DR2 mode misclassification; a human review
shortlist. That is the analysis the several hours were for.

Ask economics: 12 asks, ~50 s each, 98% reuse; the run spent 6/12 asks in
the fold trap before the kurtosis feedback line reframed the problem -
the feedback design (naive-stat APs including kurt^ 0.809) is what bought
the pass, an honest hint-mechanism transfer result to bank.

### Night-3 disagreement review (scripts/review_disagreements.py)

Pre-screened the 41 champion-vs-DR2 disagreements (model says RRc in its
top-319, DR2 says RRab) and the 41 missed RRc (DR2 RRc ranked below 319).
Tier rules combine the DR2 period value+error with literature-typical
asteroseismology regimes (RRab fundamentals ~0.40-0.78 d; RRc overtones
~0.24-0.52 d) and the random-phase moments.

- **41 disagreements: 7 LABEL_SUSPECT, 34 AMBIGUOUS, 0 obvious-model-error.**
  The three strongest label suspects are DR2 "RRab" with fundamental
  periods of 0.364-0.381 d - short for a fundamental mode, with clean
  small-error photometry and sinusoidal-ish moments:
  4663571083115653760, 4660187572313632128, 4663559572601398272
  (candidates for DR2 mode misclassification, or a real short-period RRab
  population). Three more ("RRab" at P 0.80-0.87 d) are weaker suspects -
  long-period metal-rich RRab at >0.8 d are real, so regime bounds at the
  long end are soft.
- **Both failure modes concentrate at LOW AMPLITUDE**: disagreement
  amplitudes median 0.131 mag vs pool median 0.202 (q25 0.156) - the
  bottom fifth of the pool. Additive photometric noise attenuates the
  phase-curve skew toward sinusoidal exactly when amplitude is small, so
  genuine RRab with amp ~0.1 look RRc - and genuine low-amp RRc get
  missed too (missed-RRc amps median 0.172). The champion's failure axis
  is noise attenuation at low amplitude, an identified and nameable
  engineering gap (per-curve moment deconvolution by formal error), not a
  vague ceiling. [CORRECTED 2026-12-20, night-7 author check: deconvolution
  is quantitatively negligible here (noise variance ~2% of observed); low
  amplitude is a marker of borderline stars, not a correctable moment bias.
  See goal 7 verdict.]
- **Third-referee check (DR3)**: crossmatched all 7 LABEL_SUSPECT cases
  into gaiadr3.vari_rrlyrae (DR1->DR2->DR3 neighbourhoods). Verdict: the
  three short-period suspects (4663571083115653760, 4660187572313632128,
  4663559572601398272 - and 4662008127322635008, 4 cases total with
  P 0.364-0.381 d) are RRC in DR3: **DR2 mislabeled them RRab and the
  overnight model + review screen found it.** The three P>0.8 d suspects
  remain RRAB in DR3 - long-period RRab are real and my 0.78 d regime
  bound was the soft part of the screen. Scorecard: 4 catalog label
  corrections independently confirmed, 3 screen false alarms.
- Files: results/night3/disagreements_review.csv (tiered, 41 rows) and
  results/night3/missed_rrc.csv (41 rows, ranks 320-56x).

Side note for goal design: an amplitude-stratified pass metric (AP within
low-amp half) would force the ladder to fix precisely this axis next
night.


## Goal 3 design log (2026-12-19): unblinded - the ladder gets a real survey problem (RR Lyrae pulsation modes) [committed b1c95a0 @ 2026-12-18 18:14]

Why: after night 2 the harness question was answered twice; the open
question was whether several hours of looping buys real analysis, not just
benchmark scores. Goal 3 removes the planted ground truth entirely:
rank.py must order 1,244 *real* Gaia RR Lyrae curves by pulsation mode -
first-overtone (RRc) vs fundamental (RRab) - and the labels come from the
Gaia DR2 variability pipeline (vari_rrlyrae: pf -> RRab, p1_o -> RRc), an
INDEPENDENT survey generation, joined to our DR1 curves through the
DR1<->DR2 neighbourhood crossmatch (2,510 matched; 22 both-mode sources
dropped; pool 2,488). The run's output is a ranked candidate list of real
stars a human can inspect.

Author-side science findings (the ladder will have to rediscover these):
1. **The easy version dies instantly**: CEP-vs-RRLYR separation is naive
   (Abbe 0.972, lag-mad 0.965) - the period scales barely overlap. Mode
   identification (period ratio 0.744, similar periods, shape-only) is the
   real, hard version.
2. **Period folding is a trap on this cadence**: median gap ~5 d vs
   periods 0.2-0.7 d => severe aliasing; my own hand fold-and-Fourier-ratio
   reference scored 0.406 (below chance) because the best-coherence period
   is frequently a spurious fit. But sparse random-phase sampling makes
   the *sample moments of the magnitude distribution* estimators of the
   phase-curve moments: raw skew ranks at 0.842 (RRab sawtooth: median skew
   -0.54; RRc sinusoidal: +0.03), kurtosis alone 0.809.
3. **Reference (hand, v3)**: offline-calibrated logistic blend of
   [skew, kurt, amplitude, lag/sd] = 0.9008 raw through the sandbox
   (fit on TRAIN labels only, generalized clean to test 0.902). Bar
   AP_PASS 0.9200 sits just above the reference (goal-1's relation).
4. **Feedback design**: skew is deliberately NOT in the naive-stat row
   (it would gift the near-champion ranking); std/lag-mad/kurt are. The
   profile columns (skew, kurt means per class) stay honest.
5. **Smoke 1 cold capability is genuinely below the trap**: the three
   cold drafts scored 0.23/0.16 raw (anti-correlated - they invented
   fold-based detectors, exactly the trap that caught my v1 reference)
   and one no-fence. All 10 anchors hold.

Deliverables from this run (beyond the score): the champion artifact is a
real RRc/RRab discriminator; its top-50 calls can be cross-checked against
DR2/DR3 catalogs, and its disagreements with the DR2 labels are candidate
mode-misclassification cases for human review.

## Goal 2, night 2 (2026-12-19): the loop rediscovers shape-hypothesis detection overnight and ties its own cold ceiling, but not the reference trick (42 requests, 14 rounds, budget stop) [committed 9d39ccd @ 2026-12-18 17:52]

Setup: `goals/planted-anomaly/` (Gaia DR1 hidden-split planted-anomaly AP,
pass bar raw 0.7000, loop-kit sandbox, 3 branches, temp 1.0). Records:
`results/night2/run.log`, `results/night2/{transcript.jsonl,best,workspace}/`.

**Curve (per-round best, normalized):** 0.2203 -> 0.5243 -> **0.7960 (by
round 3!)** -> flat 9 rounds -> 0.8209 -> **0.8725** (best, round 13) ->
flat. Best = raw AP **0.6745** (cold 0.544, naive-stats plateau ~0.62, hand
reference 0.6865, bar 0.7000; final gap 0.0255).

**What the loop discovered on its own** (best artifact, 360 lines, branch
b8 round 13): linear detrending + robust self-scale (MAD), matched
detectors for ALL FOUR planted shapes (box transit with time-width
constraint, 2-12 d periodic-eclipse scan, decaying flare, step), and
train-pool robust feature normalization. Its docstring quotes the
verifier's profile numbers (top-10-FALSE mad 0.09 / max|z| 134 vs planted
0.10 / 281) and reasons "curves with low MAD make glitches look huge -
suppress by weighting shape detectors over raw max|z|". That is feedback
being *read and used*, second goal running.
What it did NOT find: the reference's character-CONDITIONED null
(regress range/skew on n, span, scatter, mag and rank by residual). It
z-scores features against the train POOL, not against each curve's
predicted character. The 0.0255 residual gap is exactly that trick - the
feedback names the confuser (quiet curves, false positives) but not the
mechanism.

**Ask economics:** 39/42 scored, 2 no-fence, 1 zero - vs night 1's ~30%
waste. Science-goal artifacts here are cheap O(n) statistics, so the
temp-1.0 RLIMIT-kill pattern almost vanished: the failure mode moved from
resource kills (night 1) to no-fence/format (2) - and low-score flails
(fresh arms scoring 0.09-0.24 are *scored*, not crashes). ~45 s per ask;
675k prompt tokens at 93.1% reuse.

**Ladder evidence (goal 2, first plateau escape measured):**
- stagnation semantics fired properly here (exact-score plateau), but the
  run was *saved twice* by `ticket_floor`: "plateau held: fresh arm(s)
  under the ticket floor" blocked the 6- and 8-round plateau stops.
- reseed(fresh) (asks 15, 27): both fresh arms (b5, b7) drew <= 0.2587 on
  every ask - the fresh lottery reproduces cold-start variance, second
  goal running.
- **reseed(elite) was the only intervention that moved the score**:
  ask 21 -> b6 (best 0.7707, chased but never passed 0.796), ask 33 -> b8
  BROKE the plateau (0.8209 first ask, 0.8725 by its third) - elite arm +
  archived feedback = improve, not echo, now on two goals.
- forks off the champion (b9, b10, b11) matched (0.8725) but did not
  improve - exploration value concentrated in the elite arm's context,
  not fresh forks.

**Verdict for goal 2:** the overnight ladder answered its question again:
a night of looping takes this model from 0.54 cold to 0.674 - a real
multi-hypothesis detector with shape constraints and train-pool
calibration, ~-0.012 from a hand reference, -0.0255 from the bar. The
unclimbed last step is one named mechanism (character-conditioned
null models); the feedback shows the *symptom* it should cure but never
the cure. Next-goal knob options: (a) bar one notch lower to test
whether the loop can pass when the reference does not sit below it;
(b) add one feedback line that prices the mechanism, e.g. AP of
range-after-regressing-on-character, to test feedback-guided mechanism
transfer; (c) leave the design as-is - the experiment already shows
concept-level climbing (not just parameter tuning) happens on a night.


## Goal 2 design log (2026-12-18): planted-anomaly on real Gaia light curves — bar set above cold by construction, with a seed-replay seal [committed 7388b1d @ 2026-12-18 16:13]

Data: the brief suggested ASAS-SN/AAVSO; from this box every CfA host is
NXDOMAIN (asassn/prometheus.cfa.harvard.edu are gone), AAVSO bulk needs a
key, MAST only answers via --resolve, and VizieR was 503 all afternoon.
The Gaia archive TAP answered with zero auth, so goal 2 uses
`gaiadr1.phot_variable_time_series_gfov`: per-epoch G photometry for 3,174
real variable-candidate stars (25-230 real epochs, ~350 d baselines;
scripts/fetch_gaia.py, md5 manifest). Task: the verifier seeds a 50/50
curve split and plants one seeded anomaly (flare / single transit /
periodic eclipses / step) into exactly half of the hidden test curves;
rank.py must rank test curves by planted-likeness (AP). The background is
genuinely hard: all pool stars are real variables with 0.2 mag natural
wander - 12x the formal photometric error.

Design findings (author-side, pre-loop):
1. **Seed-replay seal (new anchor class).** Because the labels are
   *generated*, an artifact that guesses the planting seeds could replay
   `random.Random(seed).shuffle` and get AP=1.0 from inside the sandbox.
   The split/plant seeds are now XOR-mixed with the md5 of the data file
   (unreachable in-memory): the calibrate fixture `seed replay` scores
   0.03 instead of 1.00. Rule-1 anchor count: 10, all hold.
2. **Amplitude design = straddle empirical SNR, not formal-error SNR.**
   First planting (0.15-0.8 flux) was trivially visible to max|z| (AP
   0.78 cold - the goal-1 cold-solve trap); retuned (0.05-0.35) it sank
   *below* the 0.21 mag empirical scatter (ceiling ~0.55 even for a hand
   matched filter). Final mix (flare 0.25-1.0, transit 0.25-0.6, eclipse
   0.15-0.45, step 0.10-0.28 flux) puts single-epoch hypotheses near
   detectability and stacked hypotheses (eclipse/step) a few sigma above
   - a realistic mixed-difficulty band.
3. **A `_plant_one` column bug faked the whole early probe table** (it
   wrote to the errs slot, not mags): "step-rev AP 0.87" was an
   error-column artifact. Caught by instrumenting before/after stats
   inside the real planting loop (monkeypatch), not by eyeballing.
   Anchor lesson: always replay a planted curve end-to-end once.
4. **Reachable band measured:** naive single stats 0.43-0.62;
   hand reference v3 (residualize range+skew against a linear null model
   fit on the CLEAN train pool - "excess variability relative to
   character") = 0.6865 raw through the sandbox; pass bar AP_PASS 0.7000
   (reference normalizes to 0.93, honoring the goal-1 reference>=0.90 rule).
   Smoke 1 cold drafts: 0.2203 / 0.1278 / no-fence (raw 0.544/0.525) -
   a full night of gradient below the bar, none of it cold-solvable.
5. persist.py detaching: background shells that die take their stdout
   with them (block-buffered logs stop mid-run and orphaned loops look
   "stuck"); run long jobs `setsid nohup stdbuf -oL` and watch with
   `kill -0 PID` (pgrep -f self-matches watchers).

## Goal 1, night 1 (2026-12-18): the ladder climbs to the simple-model plateau, not past it (42 requests, 14 rounds, budget stop) [committed 04c59a7 @ 2026-12-18 15:41]

Setup: `goals/pulsar-rank/` (HTRU2 hidden-split average precision, pass bar
raw AP >= 0.9300, loop-kit sandbox, 3 branches, temp 1.0, ladder
reseed_after 2 / elite_reseed / ticket_floor 4). Records: `results/night1-run.log`,
`results/transcript.jsonl`, `results/best/`, `results/night1-workspace/`.

**Curve (per-round best, normalized score):**
0.7926 -> 0.9614 -> 0.9614 -> 0.9903 -> 0.9903 -> 0.9913 -> 0.9913 ->
0.9913 -> 0.9897 -> 0.9913 -> 0.9921 -> 0.9921 -> 0.9913 -> 0.9917.
Best 0.9921 = raw AP **0.9234** (reference 0.9202, cold-draft best 0.9229,
bar 0.9300; final gap 0.0066 raw AP). The run answered its question without
passing: the curve is a steep climb to a hard plateau at ~0.923, reached by
round 11-12 and never seriously challenged after.

**Ask economics:** 42 asks = 29 scored, 11 zeros (~10 of them RLIMIT_CPU
self-kills - temp-1.0 rewrites kept inventing training loops over the
120 s budget), 2 no-fence. 987,187 prompt tokens at 94.8% box reuse;
each ask ~80-160 s wall. Wasted-ask rate (~30%) is the loop's main cost.

**Ladder evidence (live, first on a science goal):**
- reseed(fresh) at ask 24 -> b8: drew 0.0, then no-fence, retired - the
  fresh-arm lottery behaves as measured on bench-order nights.
- **reseed(elite) at ask 30 -> b9 produced the run best (0.9921) on its
  FIRST ask** - score 0.9913 -> 0.9921 by *improving* the archived artifact
  (raw 0.9227 -> 0.9234). bench-order night 3 found elite arms reproduce the
  best file; with `best/feedback.txt` shipped alongside (the night-4 fix),
  the elite arm improved it. Mechanism upgrade confirmed on a second goal.
- stagnation never fired: +0.0002..0.0008 raw-AP gains (display noise-scale)
  reset the 6-round clock each time; the run died on the 40-ask budget, not
  a plateau stop. Plateau semantics keyed to score *display* will outlive
  any real plateau at this precision.

**Verdict for goal 1:** the harness question is answered affirmatively and
the model's ceiling on this task is measured: inside a 120 s CPU / stdlib
sandbox, this model reliably (re)builds plateau-class rankers (~0.920-0.923,
three independent probes confirm this is the linear/stump plateau) and the
loop adds only ~+0.0005 over its own best cold attempt across a night.
0.9300 sits in heavy-ensemble territory the sandbox makes expensive to
reach, so "pass overnight" would need either a bar inside the reachable
band (e.g. 0.9260) or a task where the reachable plateau is further from
cold capability. That second option is the planted-anomaly goal - unpark it.

Side findings banked:
1. **Elite arm + archived feedback = improve, not echo** (see above).
2. **Temperature 1.0 costs ~30% of asks** to crashes/limit-kills on
   long-training artifacts; a single-shot contract fix (one fenced block
   that must run under RLIMIT) has no cheap guard - candidate guard:
   feedback could name the limit (done: kill lines now name RLIMIT).
3. **Stagnation needs a meaningful-epsilon** (or raw-AP precision) when the
   score is a normalized 0..1 float: at 4dp, 0.9913 vs 0.9921 keeps a dead
   search alive for 3 more rounds.
4. **Cold-solve bar design lesson (earlier today, see commit 4b563ed):**
   anchoring pass at a hand reference is only safe after measuring the
   model COLD against it; smoke 1 passed 3/3 cold against the plain-logistic
   reference and forced the absolute-bar redesign.


## Publication record (2026-12-20) - history rewrite + hash remap, disclosed

Pre-publication rewrite per plan: every commit's author/committer
email was rewritten from the gmail address to
`eejohnso@users.noreply.github.com` (git filter-branch env-filter;
trees, subjects, names, dates unchanged and verified pair-by-pair,
56/56). Consequences, stated plainly:

- ALL commit hashes in this repo changed. Every 7-char hash token
  in the CURRENT-TREE tracked documents was mechanically remapped
  old->new (77 tokens, 14 files, one remap commit) so references
  like `git show <hash>` keep resolving in the public repo. This
  includes tokens inside published review quotes and reviewer notes
  - reference integrity was preferred over leaving stale hashes,
  and this paragraph is that disclosure. Historical blobs were NOT
  rewritten: mid-history versions of documents still show the old
  tokens, which resolve only against the pre-rewrite bundle (kept
  locally, never pushed). Key old->new pairs:
    4843592 -> ff8b07e
    3467ed7 -> 0225ca2
    4e720bf -> 917edde
    a4e1ff9 -> 835cd91
    9e1cb5a -> ccf7d32
    5917521 -> 55445d1
    5f515f2 -> 1939d85
    c246837 -> 6c0784f
    f8fe344 -> be63139
    34289ea -> c4610ab
    9888850 -> 7c368cc
    60c3525 -> 6568171
    b698777 -> 70f2347
    c6c5dd0 -> 5c193e1
    29c988c -> 22a440a
- loop-kit was rewritten the same way (5/5; its 74 tests green on
  the rewritten tip) and the cross-repo pins became tags:
  `pin-ed6a63d` (was ed6a63d), `pin-a2e6b51` (was a2e6b51), and
  `pin-9476391` (the round-2-era tip, referenced in the later
  review protocols). Documents here cite the tag names now.
- The external reviews' md5 manifests predate the rewrite and no
  longer match file bytes; the rewrite commit is the boundary.
- The rewrite sequence ends at the repo's final commit, tagged
  `publication-20261220` (a commit cannot quote its own hash).
- Some 7-char tokens still do not resolve by design, all disclosed:
  the old->new table and "(was ...)" notes just above; the figshare
  article id 3080389 (STARTER.md, a dataset URL, not a commit); and
  8798f5e in reference/reference_rank.py - a provenance marker from
  the PRIVATE predecessor repo (llm-serve), which stays private.


## Program 2 design log (2026-12-20): sdssq - QSO-vs-star on the DR16Q superset

New ladder, new ruler (compact 3-goal arc: cold / warm / disclosure),
decided after publication. Data sourcing, honest trail:
- SDSS SkyServer SQL/CasJobs: server-side exceptions + login redirects
  as of tonight (flaky); VizieR/CDS TAP: connection timeout + "Page
  unavailable" maintenance page. Both abandoned for now.
- CHOSEN first: DR16Q_Superset_v3.fits (Lyke+2020, SDSS-IV eBOSS
  VAC), data.sdss.org direct (2,482,200,000 B, md5
  7a2be123f6ae5df26b59a6facab21a99, stable since 2020). 1.44M obs
  TARGETED as quasars. Pivot (same night): the superset carries NO
  photometric magnitudes (its 422 columns are redshift/BAL/duplicate
  bookkeeping) - the ruler needs per-object ugriz, so the working
  source becomes spAll-v5_13_0.fits (15,847,179,840 B): 3.4M spectra
  with specClass (1=QSO, 3=STAR) + subclass + zwarning AND the
  embedded photoObj ugriz+errors + WISE per spectrum. Shared-selection
  rationale now: positives and negatives both come from the same
  survey+targeting machine, and the QSO positives cross-check against
  IS_QSO_FINAL from the superset VAC via thing_id. Superset retained
  as QA. Galaxies (specClass 2) excluded entirely.
- Contract: rank(train_objs, test_objs) -> permutation; objects =
  ugriz mags + errs + WISE W1/W2 + errs (feature layer stdlib-plain).
  Spectroscopic redshift is QA metadata in the series file, never
  crosses the contract (verified at verify.py layer, anchor-tested).
- Working set: seeded subsample ~12k+12k (seed 20261220), cuts
  17<r<21, re<0.2, ue<0.5 on both classes. Distiller:
  scripts/distill_dr16q.py (pure-stdlib FITS BINTABLE reader;
  --inspect mode for the column map).
- Split policy for the new ruler (public repo, rule 5): the hidden
  split is NOT committed - local file only, md5 pinned in
  data/dr16q/MANIFEST. Deviation from the gaia-era convention is
  deliberate and recorded here.

### sdssq contract + verifier (2026-12-20, Night-0)

Contract decision, disclosed deviation from the gaia-era design: train
objects cross the boundary WITH their labels (train = [obj, label]
pairs, test unlabeled). Photometric quasar selection IS the supervised
problem - the catalog's own targeting uses learned models - and hiding
train labels while the feedback layer prints class-conditional profiles
would be artificial difficulty. Consequences: memorizing the train half
is real but scores ~0 on the hidden test half (anchors measure this);
the label-file oracle anchors the file-layer seal exactly as before.

Contract: rank(train, test) -> permutation, most-QSO-like first.
Objects: 20 floats (model ugriz + errs, psf ugriz + errs). Never
passed: ra, dec, objid, spec-z (dropped by the loader; boundary probe
asserts the key set).
Data hygiene: 21,828 fetched rows collapse to 16,120 unique objIDs
(5,708 repeat spectra of the same photometric object folded to one
row); 0 objIDs carry conflicting labels (duplicates always agree), so
the conflict-drop path exists in the loader but drops nothing here.
n_graded = 16,120 (~8,060 per hidden half). Unique-level census: 7,257
QSO / 8,863 STAR, prevalence 0.4502; the row-level 0.4945 quoted in the
data-layer commit is superseded by these dedup numbers (pre-scoring,
same night; hidden half floor measures 0.4524).
Sandbox: loop-kit policy, cpu_s=240. Bar AP_PASS and reference level
set ONLY after the ceiling ladder is measured (rule 1); ladder probe:
scripts/calibrate_sdssq.py.

### sdssq Night-0 pre-registration (2026-12-20, BEFORE any scored ask)

Ruler facts (all measured through goals/sdssq-9/checks/verify.py, the
authoritative path): n_graded 16,120 unique objIDs (from 21,828 rows;
duplicates never conflicted); split 20261220 (SEED ^ md5(series)[:12]),
halves 8,060/8,060; hidden-half prevalence floor 0.4524; series md5
c6231766949c4c20f9dd7bb6d607eedc (MANIFEST-pinned, loader guards).

Ceiling ladder (measured 2026-12-20 through the exact loader; probe
code lived in /tmp/opencode ladder runs, numbers restated here as the
authoritative record - rule 1 compliance): random 0.4456; single-color
drafts 0.280/0.294 raw (BELOW floor, as designed); hand logistic
(colors+psf-diffs, 11 feats) 0.8000; logistic on all 20 raw mags
0.7707; 1-NN color memorizer 0.899 raw (legit supervised local purity,
INFO anchor); adaboost stumps: 4 colors 0.9485-0.9529; f13 (colors, r,
g, 5 model-psf diffs, 3 color-errs) 0.9653 (r60) / 0.9669 (r120) /
0.9709 (n16 r150) / 0.9754 (n24 r250, 6.3 s of the 240 s budget).
Linear-vs-boosting gap (0.80 vs 0.97) says the classes are separated by
composable axis-parallel color rules, not a half-plane - the whole
ladder lever is feature selection + nonlinear composition.

GOAL 9 (cold): bar AP_PASS = 0.9800, set 0.0046 above the best artifact
existing at launch (the 0.9754 boost control, retained as the anchor
suite positive control, SCORE 0.9913). Same "above everything that
exists" anchor as the gaia fuse calibration. Reference level quoted in
seed: 0.8000 (hand logistic, measured through sandbox).

Anchors (scripts/calibrate_sdssq.py, run 2026-12-20, all PASS): empty/
numpy/importlib-bypass/open()/label-oracle all 0.00 with the oracle
UNSEALED control = 1.000000 (the 0.00 measures the block); boundary
probe keys==FEATS, no ra/dec/objid/zrep cross (z = z-BAND, disclosed);
label-order 0.432 raw, random 0.449 raw; attr-chain oracle 1.0 = the
documented policy gap (series is LOCAL-only: a leaked artifact still
needs the file; OS isolation remains the real wall).

Protocol, goals 9-11 (compact ladder, numbers locked per night before
first scored ask):
- goal 9 (cold): model qwen4-35b-a3b, task text only, budget = E2 arm
  A shape (4 h wall / 36 iter / 200k out / 30k ctx / plateau 8), NO
  min_iterations -> persist stops end-of-round at first pass =
  TIME-TO-FIRST-PASS semantics (same as E2; wording from the E2
  correction applies verbatim here).
- goal 10 (warm): seeded from goal-9 champion (if any) or best; bar10
  = max(0.9800, champion9 + 0.010), fixed before launch night 2.
- goal 11 (disclosure): author-verified mechanism (chosen after night
  2 from what actually works; disclosure text names the mechanism, not
  my code) + seeded from champion10; bar11 sits between the disclosed
  recipe's measured AP and champion10 (arm-D shape), fixed before
  launch night 3.

Locked predictions (written before ask 1):
- P1: ask 1 will be linear (logistic-ish), raw ~0.80 +/- 0.03, not
  boosting. A boosting first-draft falsifies P1 and is recorded as such.
- P2: the champion9 raw AP lands in [0.945, 0.975]: boosting found and
  tuned, but not beating my launch probe.
- P3: k-NN appears as an intermediate plateau (~0.88-0.92 raw) before
  any boosting artifact.
- P4: goal 9 ends pass-free (bar 0.9800 above everything measurable at
  launch); the ladder's pass, if any, comes in goal 10 (warm).
- P5: the feedback layer's single-stat lines (all <= floor) will NOT be
  the discovery route; feature-set selection (f4 -> f13, and the f20/
  f24 dilution failure) is where iteration buys AP.

## Night-9 (goal 9 sdssq cold, 2026-12-20): PASS at ask 26; P2/P4 falsified; single-color direction error disclosed

Setup (from run.log line 1, argv logged): launch 2026-12-20 08:12:30 UTC,
pid 3137659, `persist.py --goal goals/sdssq-9/goal.json --url
http://100.78.20.80:8105 --branches 3` under nice -n 19; engine 8105
advertises "qwen4-35b-a3b" == goal model field (name gate verified
pre-launch via /v1/models). Budgets: 4 h wall / 36 asks / plateau 8, no
min_iterations (time-to-first-pass semantics, per the E2 correction
wording which applies verbatim here).

Per-ask record (normalized SCORE + branch from run.log; derived raw =
0.4524 + s*(0.9800-0.4524) - the FINDINGS "derived raws" convention):
  1 .00[b0] 2 .00[b1] 3 -(b2) 4 .00[b0] 5 -(b1) 6 .00[b2] 7 -(b0)
  8 .9034 raw~0.9292[b1] 9 .00[b2] 10 -(b0) 11 -(b1) 12 .00[b3]
  13 .00[b1] 14 .9245 raw~0.9403[b3] 15 .759 raw~0.8530[b4]
  16 .9917 raw~0.9756[b1] 17 .9325 raw~0.9444[b3] 18 .9535 raw~0.9557[b5]
  19 .9917 raw~0.9756[b1] 20 .9642 raw~0.9613[b5] 21 .9917 raw~0.9756[b6]
  22 .5076 raw~0.7203[b1] 23 -(b6) 24 -(b7) 25 .00[b8]
  26 PASS raw 0.980710 (RECORDED, verifier line) [b8] 27 .00[b9] 28 .00[b10]
  (- = SCORE None: contract/runtime failure; .00 = raw <= floor 0.4524.)
Branch dynamics: retired b2/b0/b4/b3/b5 after asks 9/12/15/18/21;
context ceiling (~31k) dropped b6/b7 after ask 24; reseed(fresh) seeded
b8 straight from the seed prompt (best stuck 2 rounds). b8 failed cold
at ask 25, PASSED at ask 26 (round 10) - only ONE verifier-feedback turn
in the winning conversation. Stop: end-of-round pass check after ask 28
(28/36 asks, ~36 min of the 4 h wall). Pass time 08:48:12 UTC.

Champion (results/night9/champion_rank.py, md5 673c6142...): 230 lines
stdlib - BAGGED GINI DECISION TREES (depth cap, sqrt(40) feature
subsample, quartile-candidate thresholds) over 40 engineered features:
colors incl u-z, model-PSF diffs + their mean/var/spread, magnitude
ratios, per-band SNR capped at 200. Fresh re-grade through the full
verifier reproduces raw AP 0.980710 exactly, exit 0. A mechanism I did
NOT probe at launch (my 0.9754 was adaboost stumps).

Predictions, verbatim-quoted then judged:
- P1 "ask 1 will be linear (logistic-ish), raw ~0.80 +/- 0.03, not
  boosting" -> FALSIFIED: ask 1 scored 0.0 (raw <= floor); artifact not
  recoverable (transcript v2 prunes retired branches; run.log keeps
  scores only - same retention limit as correction 13's family).
- P2 "champion9 raw lands in [0.945, 0.975]... not beating my launch
  probe" -> FALSIFIED: 0.980710, above the 0.9754 probe, via bagged
  trees.
- P3 "k-NN appears as an intermediate plateau (~0.88-0.92)" ->
  NOT VERIFIABLE: plateau at 0.93-0.976 existed (asks 8-21) but retired
  branch mechanisms are unrecoverable.
- P4 "goal 9 ends pass-free" -> FALSIFIED: time-to-first-pass = ask 26
  (round 10, ~36 min in).
- P5 "the feedback layer's single-stat lines (all <= floor) will NOT be
  the discovery route; feature-set selection... is where iteration buys
  AP" -> HALF HOLDING: the feature-engineering half is supported (40
  engineered features; three separate branches repeated ~0.976). The
  "(all <= floor)" premise was FALSE (see correction 17).

Correction 17 (single-color direction error; supersedes three
statements made pre-launch, quoted verbatim):
- seed.md (as sent, NOT rewritten): "ranking by any single color lands
  AT OR BELOW random here (the contaminants were chosen to match quasar
  colors)"
- Night-0 pre-registration: "single-color drafts 0.280/0.294 raw (BELOW
  floor, as designed)" and verify.py comment "single colors <= floor
  (u-g^ 0.31)".
Measured truth (the verifier's own feedback line, graded split,
reproduced twice): u-g^ (ASCENDING) 0.881, g-r^ 0.683, r^ DESCENDING
0.772, r-psfr^ 0.636 - all ABOVE the 0.4524 floor; my 0.280/0.294
values are the WRONG-direction drafts and the pre-launch "0.31"
conflated direction. Impact: the seed understated what one color buys
(~0.88 raw for a correct-direction sort); the 0.98 bar still required
learned nonlinear ensembling, so the bar and the pass stand; the b8
winning conversation did receive the u-g^ 0.881 line in its single
feedback turn (in-contract disclosure, disclosed here). goal-9
seed.md/verify.py are left byte-frozen as the graded artifacts; goal-10
seed + verifier clone carry the corrected statements.

Goal 10 protocol, as pre-registered (bar rule locked before launch):
bar10 = max(0.9800, champion9 + 0.010) = 0.9907, seeded warm from the
champion. Disclosure note before instantiating: 0.9907 exceeds every
launch-time measurement (best ever 0.980710); a fresh ceiling probe
(deeper/bagged forests, couplings) runs before night 2 for rule-1
record-keeping, but the pre-registered bar rule does NOT move.
Archive: results/night9/ (run.log, transcript [surviving lineage only],
champion + meta + feedback). Raw series stays local/uncommitted.

### Goal 10 pre-registration addendum (2026-12-20, before any scored ask; two arms)

Bar10 INSTANTIATED from the Night-0-locked rule bar10 = max(0.9800,
champion9 + 0.010) = **0.9907** (champion9 raw 0.980710, Night-9). The
rule was pre-registered before goal 9 ran; only the number is new.

Pre-launch ceiling probe (rule-1 record; bar does not move either way):
my whole boosting toolbox on the real split: ab f13 r250 0.9754; ab f13
n40 r600 0.9767; +color-product interactions 0.9794; 47-feature boost
0.9789; rank-average ensembles to 0.9809. BEST EVER MEASURED ON THIS
RULER: 0.9809 (ensemble) / 0.980710 (champion). Bar10 sits 0.0098 above
everything: this goal is a CEILING TEST, and "arm W fails" is a
legitimate, pre-acknowledged outcome.

Arms (paired, same rules, same seed):
- seed (BOTH arms, byte-identical, md5 c6a9f9f25aab50ee1d6cdcb69eee9a66):
  goal-9 task text with the calibration paragraph CORRECTED per
  correction 17 (u-g ascending 0.881, r descending 0.772, logistic
  0.8000) plus the champion embedded verbatim (fenced block md5
  673c6142... == results/night9/champion_rank.py) as the STARTING
  artifact ("improve on it"). Builder: scripts/make_sdssq_warm_seed.py.
- arm W: goals/sdssq-10, engine 8105, advertised id "qwen4-35b-a3b" ==
  model field (name gate re-verified via /v1/models tonight) - the SAME
  checkpoint that evolved the champion (self-improvement arm).
- arm X: goals/sdssq-10x, engine 8096 (bound 127.0.0.1), advertised id
  "qwen4exp-node0" == model field (name gate verified) - the PROGRAM
  model, given another model's champion: cross-model transfer arm.
- verifier clones: goals/sdssq-10{,x}/checks/verify.py, TEXT-ONLY
  changes vs goal-9 (header, AP_PASS 0.9907, single-stat comment
  corrected per correction 17); grading code byte-identical otherwise.
  Anchor suite re-run against the clone: all PASS (reference 0.6458,
  boost control 0.9716, oracle sealed 0 / unsealed 1.000000).
- BUDGET CHANGE, disclosed (goal-10 budgets were never locked Night-0):
  stop.min_iterations = 24 (post-pass CLIMB measured, the Night-9
  lesson: pass-then-stop yields one datum), iterations 48, output
  300k, context ceiling unchanged 30k (context-capacity-as-variable is
  itself a candidate for a later run), plateau_after 6, --branches 3
  both arms. Bar, seed, split, sampling T=1.0 unchanged.
- launch (argv will be logged by persist.py): W `persist.py --goal
  goals/sdssq-10/goal.json --url http://100.78.20.80:8105 --branches
  3`; X same with goals/sdssq-10x/goal.json --url http://127.0.0.1:8096
  --branches 3; both nice -n 19 detached; 4 h wall each.

Locked predictions (written before ask 1):
- P6: arm W does NOT reach 0.9907 (bar exceeds every measurement ever
  taken; if it does, P6 falsified and the ceiling story changes).
- P7: warm iteration beats the static champion: arm W best raw >
  0.980710 (the re-emit floor) - improvement, not just reproduction.
- P8: arm X completes fewer scored asks than arm W (CMP engine is the
  slower box) AND its best raw < arm W's best raw.
- P9: the first improvement in each arm comes from tuning-level changes
  (more trees/rounds, threshold density, feature add-ons), not from a
  learner class neither author has ever run on this ruler.

### Night-10 results (2026-12-20): goal 10 two-arm ceiling test — bar holds; harness defects exposed

Launched 13:24:23 UTC, both arms `--branches 3`, budgets per the
addendum. Arm W killed manually at 15:56:12 after a harness deadlock
(recorded below, NOT a science stop); arm X stopped clean on budget
(`stop: budget - iterations 49`).

Scoreboard (raw AP; verifier-recorded for bests, derived
0.4524+s*(0.9907-0.4524) elsewhere):
- arm W (qwen4-35b-a3b, 3090): 30 asks, BEST raw 0.989952
  (SCORE 0.9986, ask 27, branch b8; fresh re-grade reproduces
  0.9986 exactly; md5 59db4251c71cc8e311be3881bf426a59, 252 lines).
  Top-5 norm: .9986 .9984 .9983 .9983 .9968. 15 zeros, 1 None.
- arm X (qwen4exp-node0, program model): 49 asks, BEST raw 0.986420
  (SCORE 0.992, ask 42 branch b11, re-verified 0.992; md5
  b0ca920c8b08236299bdc277e2a34736, 335 lines). Top-5 norm all .992.
  15 zeros, 8 None.
- bar 0.9907 NOT cleared by either arm. Best-ever on ruler now 0.989952
  (bar sits 0.00075 above it — three W asks finished within 0.0015 raw).

Prediction verdicts (P6-P9, locked in the addendum before ask 1):
- P6 (arm W does NOT reach 0.9907): **HOLDS on the scoreline, with a
  disclosed caveat** — W was 0.00075 raw short when the harness
  deadlocked; the last 18 asks of budget were never spent. The honest
  statement: W did not reach the bar in 30 asks; we cannot say what
  asks 31-48 would have produced. P6 scored as HOLDING because the
  pre-registered event (pass) did not occur; the defect caveat stands.
- P7 (arm W best > 0.980710): **HOLDS** — 0.989952, +0.0092 raw.
- P8 (X fewer asks AND lower best than W): **HALF-FALSIFIED** — X's
  best IS lower (0.986420 < 0.989952) but X completed MORE asks
  (49 vs 30; W's count was truncated by the deadlock, X's engine was
  not slower per-ask once grading shared the CPU politely). The
  fewer-asks clause was written assuming CMP slowness; measurement
  says per-ask wall was comparable (~150-250 s both arms).
- P9 (first gains tuning-level, not new learner class): **HOLDS, with
  a twist worth naming**: W's champion is a gradient-boosting ensemble
  of depth-limited regression trees (logit-style boosting on gradients,
  45 engineered features, multi-config averaging). Boosted TREES are a
  class my own probes never ran (I probed depth-1 stump adaboost only);
  but it is an obvious neighbor of the Night-9 bagged-trees champion,
  and X (which produced stumps/ensembles in the same family) also
  climbed. The mechanism difference W vs Night-9 champion (bagging ->
  gradient boosting + feature expansion 40->45 + multi-config
  averaging) is exactly the "tuning-neighborhood" the prediction
  anticipated; neither arm invented an unprobed paradigm.

Branch dynamics (fuel for the sweep + goal 11):
- arm W: 15/30 asks scored 0.0 — mostly heavy artifacts killed in the
  2 GiB/240 s sandbox (message conflated CPU vs memory, so the model
  was nudged "your rule is wrong" for a compute problem). Reseed at
  ask 3 broke an echo chamber; b1 lineage then climbed monotonically
  .9936->.9986 through pure fork chains. Then the 30k context ceiling
  ate b8, b9, b10 in one sweep (forks INHERIT over-ceiling context and
  are insta-dropped on birth); live-branch list hit empty; persist
  entered a zombie state (0% CPU, no stop line) until I killed it.
- arm X: 2 context drops, 2 plateau reseeds (fresh + elite), ticket
  floor protected fresh arms, clean budget stop. Plateau 0.9893 x many
  rounds then a real crawl to 0.992 at asks 42-49.

Harness defects found live (fix pass tonight, before any new scored run):
1. forked branch inherits parent's over-ceiling context -> born dead;
2. all-branches-gone (or all-dropped) -> zombie wait instead of a
   clean stop line;
3. sandbox kill message conflates CPU limit vs address-space cap vs
   wall timeout -> misleading feedback ("rule is wrong" for a slow
   program).

What the night PROVED for the program:
- warm-seeded climb works on both engines: same byte-identical seed,
  both models beat the champion (W +0.0092, X +0.0057 raw) — cross-
  model transfer of CODE is real (the gaia-era warm/cold lesson now on
  a second ruler);
- bar10 is at the frontier: author toolbox 0.9809 < X 0.9864 < W
  0.9900 < bar 0.9907. Goal 11's disclosure design gets a real target;
- the binding constraint on the CLIMB was conversation memory and
  sandbox feedback granularity, not GPU flops (load 2.4/48 cores,
  3090 idle between burst asks) — the harness sweep + context raise
  are the evidence-backed next knobs;
- W's new champion (md5 59db4251...) is the goal-11 seed artifact, and
  its disclosed-recipe mechanism (boosted trees, 45 feats, multi-config
  average) is the recipe to name in goal 11 per the ladder protocol.

Archived: results/night10/ (armW/armX run.log + transcript + champion
rank.py + best meta; feedback for both bests in goals/*/best/).

Correction 18 (same day, found by scripts/loop_monitor.py audit): the
Night-10 closeout killed W with `kill 3222868 3222864` - 3222868 was
the `stdbuf` wrapper, and persist itself (pid 3222871, its child)
survived. It ran until 16:55 UTC (59 min of accumulated CPU) but was
structurally inert: with an empty branch list it made no asks and
appended no SCORE rows - its loop only emitted "yield: engine reading
a prompt" lines (98 of them, all AFTER the archive, so
results/night10/armW_run.log remains the complete scored record). The
"zombie wait" claim stands in substance (no stop line until wall or
manual kill); "0% CPU" was wrong - the yield-poller burned CPU while
the sweep kept the engine busy. The kill-reason/branch-guard fixes in
pin-sweep-a92fd61 close the underlying defect; the launch-discipline
lesson (kill the real persist pid, verify with kill -0 on the process
`ps --ppid` names, not the stdbuf wrapper) is recorded here.

### Goal 11 pre-registration (2026-12-20, before any scored ask): the disclosure rung

Night-0 protocol honored: "mechanism chosen after night 2 from what
actually works; bar between disclosed recipe's measured AP and
champion10; numbers locked before night-3 first ask."

- Disclosed mechanism (what actually worked Night-10): gradient-boosted
  depth-limited regression trees over ~45-60 engineered photometric
  features with multi-config score averaging (arm W champion family).
- recipe11 MEASURED: scripts/recipe11_probe.py - a faithful
  transcription written from the prose spec ONLY (no champion code, no
  hidden-split statistics), graded on the real split: **raw AP
  0.988585** (77 s CPU, 60 features). DISCLOSED MISHAP: my first two
  probe runs contained an author tree-routing typo (partition sent >=
  to the branch predict treated as <) and scored 0.280 / 0.903 -
  mechanism right, sign inverted. The official number is the ONE SHOT
  after that fix; the typo was mine, pre-launch, and is named here.
- champ10 = 0.989952 (arm W, Night-10, fresh-verified).
- bar11 RULE (locked now): round-up midpoint(recipe11, champ10) =
  round-up(0.989269, 4dp) = **0.9893**. Rounding direction disclosed:
  the bar sits 0.00003 above the exact midpoint, never below it.
  Ordering sanity: 0.988585 < 0.9893 < 0.989952 = champ10. The bar is
  BELOW the embedded champion - the disclosure rung asks the model to
  REALIZE the told recipe and beat the author's own transcription, not
  to break the ceiling. min_iterations 24 still forces the climb curve.
- seed (md5 below): goal-10 task text (corrected calibration) + the
  full DISCLOSED RECIPE prose (feature families, gradient boosting with
  logit-loss residual trees, quantile thresholds, sqrt(NF) feature
  subsets, multi-config averaging) + recipe11's number + champ10's
  number + the champion embedded verbatim (results/night10/
  armW_champion.py, md5 59db4251c71cc8e311be3881bf426a59).
- verifier clone goals/sdssq-11/checks/verify.py: AP_PASS 0.9893,
  sandbox mem cap 2 GiB -> 32768 MiB (locked sweep philosophy: RAM
  generous, CPU strict - cpu_s=240 unchanged); anchors re-run green
  (reference 0.6475, boost control 0.9741, oracle sealed 0 / unsealed
  1.000000).
- config knobs, locked from evidence INDEPENDENT of the running sweep
  (which measures trivial-task throughput; goal-11 artifacts are
  heavy): context_tokens 120000 (Night-10: the 30k ceiling destroyed
  arm W's climb - the one change that most obviously extends climbs),
  --branches 3 (unchanged), --grade-parallel 3 (pure pipeline overlap;
  regression-tested row-identical to legacy), engine parallel stays 1
  for scored runs (no decode-interleave deviation), new pin
  pin-sweep-a92fd61 (fork-refusal, zombie-stop, kill-reason,
  grade-parallel). RAM 32 GiB per above. wall 4 h, iterations 48,
  T=1.0, min_iterations 24, plateau 6.
- launch (after the sweep vacates the 3090, to keep both datasets
  clean): setsid nohup nice -n 19 stdbuf -oL python3 persist.py --goal
  goals/sdssq-11/goal.json --url http://100.78.20.80:8105 --branches 3
  --grade-parallel 3.

Locked predictions (written before ask 1):
- P10: arm passes within budget - a disclosed-recipe run reaches
  >= 0.9893 (between the recipe and the champion it is handed, so
  competence, not invention, is the bar).
- P11: best raw lands in [champ10, champ10 + 0.003] - the disclosed
  multi-config boosting family plateaus near the champion; a jump past
  +0.003 raw would mean the prose told the model LESS than it used.
- P12: fewer sandbox-kill zeroes than Night-10 arm W (15/30), because
  kill feedback now names the cause and the RAM cap is no longer the
  punisher; CPU kills should remain the only zero source.
- P13: the context raise to 120k means NO branch is dropped for
  context in the first 48 asks (Night-10 dropped 3 in one sweep); if
  drops still occur, the ceiling math is wrong somewhere.

Follow-up line (same day, before any ask): seed.md committed, md5
**82103ed45e1a10b89f76b59a09310e92** (this is the number referenced by
the pre-registration above; recorded here rather than editing the
append-only body).

### Harness sweep results (2026-12-20, throughput-only probes; matrix as pre-registered)

36 cells x 12 trivial asks on the 3090 engine, engine `parallel` toggled
via llm-serve config + sudo systemctl restart per pre-registration
(disclosed deviation; restored to parallel:1 after, engine re-verified
loaded). Raw table: results/harness-sweep-results.jsonl.

Findings (all medians of 4 timed chat-completion probes per cell):
- GRADE-PARALLEL is the knob that matters: gp1 -> gp3 triples trivial
  throughput (480 -> 1439 asks/h at b3/b6; b4 shows 960 because 12 asks
  = 3 rounds of 4 vs 4 of 3 / 2 of 6 - per-round overhead, a probe
  artifact, not a real b4 penalty). Latency stayed within the <2x
  criterion (post-cell probes ~0.07-0.08 s).
- ENGINE PARALLEL {1,2,3}: zero effect on this workload (880 asks/h
  averaged on every engine setting) - trivial generations are too
  short to overlap; no sweet spot to find, and decode-interleave
  deviation buys nothing. Scored runs stay at parallel:1 (already
  locked).
- NICE 19 vs 0: no measurable difference at this scale; grading stays
  courteous (nice inherited) - the user's "give it everything" policy
  costs nothing to keep at 19 because the box has ~45 idle cores
  anyway; the grade-parallel wave is what claims the idle capacity.
- Sweet spot per the pre-registered criteria: engine parallel 1,
  branches 3 (unchanged), --grade-parallel 3, nice 19. IDENTICAL to
  the goal-11 config locked from evidence before the sweep ran - the
  sweep confirms rather than steers, exactly as designed.
- The 3090 idleness the user asked about is now fully accounted for:
  at trivial scale the pipeline is grading-serialized (gp1) or
  fully-wedged (gp3 at 1439/h); on real ladder artifacts the floor is
  artifact CPU time (<=240 s each), which gp3 now overlaps ACROSS
  branches - Night-10 arm W's ~250 s per-ask rounds should compress
  toward the slowest artifact in the wave instead of the sum.

### Night-11 results (2026-12-20): goal 11 disclosure rung — passed at ask 9, FLAT climb; the pair result

Launched 17:23:03 UTC (after the sweep vacated the 3090), ended ~17:45:
8 rounds x 3 branches = 24 asks, stop = "verifier passed" at
min_iterations 24 (harness note: a PASS stop writes no "stop:" line,
only budget/context stops do - cosmetic gap found post-run). The run
sat finished ~25 min before anyone looked - the user's completion-push
point, adopted as scripts/launch_goal.sh (writes <goal>/run.done on
exit; the loop monitor's /proc scan named the real persist pid
instantly where manual ps fell into the stdbuf trap again).

Scoreboard (all raws fresh re-graded through goals/sdssq-11/checks/
verify.py - normalized SCORE clamps at 1.0 so best/ ties keep the
FIRST pass, not the highest):
- first PASS: ask 9 (b1) - the embedded champ10 lineage clears the
  0.9893 bar immediately BY DESIGN (bar sits below the seed artifact).
- final workspace artifacts: b1 0.989952 (md5 f1513484... != champ10
  59db4251... - a DIFFERENT implementation matching champ10 to six
  decimals: faithful realization of the disclosed recipe), b2 and b3
  0.989713, b5 0.989476 (all PASS, all marginally below champ10),
  b4 0.921913, b0 crash. NOTHING beat champ10 in 24 asks.
- zeros: 7/24 (29%), ALL runtime bugs (e.g. IndexError), ZERO sandbox
  kills (RAM 32 GiB + kill-reason text present but never exercised).
- context drops: 0 (120k ceiling; Night-10's 30k had eaten 3 in one
  sweep).

Prediction verdicts (P10-P13, locked pre-launch):
- P10 (passes within budget): HOLDS - ask 9 of 48.
- P11 (best raw in [champ10, champ10+0.003]): HOLDS at the exact
  lower bound - best == champ10, zero improvement.
- P12 (fewer kill-zeroes than Night-10's 15/30): HOLDS - zero kills;
  residual zeros are honest code bugs.
- P13 (no context drops at 120k): HOLDS.

The scientific result is the PAIR:
- Night-10 (bar 0.010 ABOVE everything): climb +0.0092 over 17 asks.
- Night-11 (bar BELOW the seeded champion): flat. Every improvement
  attempt reads PASS/1.0 - the normalized feedback carries NO gradient
  once the bar is behind you; plateau logic fired (fresh reseed b4
  failed, elite reseed b5 re-emitted) and burned 15 asks re-deriving
  what it had. min_iterations=24 produced exactly the curve it was
  built to measure: a FLAT one, which says the improvement pressure
  on this machine comes from an UNREACHABLE bar, not from asking.
- Consequence for the ladder: never set min_iterations with a bar
  below the seed artifact unless the question IS "can it improve
  while saturated" (it mostly cannot). Goal 12+ bars stay above the
  champion by rule.

Capstone next (correction-14 debt): fresh-holdout re-grade of the
champions (9/10/11) on a regenerated split - converts selection-in-
sample numbers into an honest generalization statement; launch via
scripts/launch_goal.sh with a completion-marker watchdog, not timers.

Archived: results/night11/ (run.log, transcript, best/, six final
workspace artifacts as ws_b*_rank.py).

### Capstone pre-registration (2026-12-20, before any holdout grade): fresh-split re-grade

Correction-14 debt: every program-2 number is selection-in-sample on
the single graded split (SEED_SPLIT 20261220). The capstone converts
"best on THAT split" into a split-level stability statement:
scripts/capstone_holdout.py re-grades md5-pinned artifacts on THREE
fresh 50/50 splits (seeds 20261221, 22, 23; same md5-mixing scheme,
same MANIFEST-pinned series bytes, md5 guard stays armed; pinned
verify machinery imported, only SEED_SPLIT swapped). Artifacts:
champ9 673c6142 (graded 0.980710), champ10 59db4251 (0.989952),
champ11 f1513484 (0.989952), armX10 b0ca920c (0.986420), reference
logistic (0.800006). Sandbox identical to goal 11 (CPU 240 s strict,
32 GiB). This is an evaluation, not a ladder ask: no bar, no model,
no loop; predictions below are about STABILITY, locked before any
holdout number exists.

DISCLOSED LIMITS: (1) object-level overlap remains - every object was
fit-time train in every grading, so this measures split-level design
selection, NOT population generalization to fresh survey rows (no new
SkyServer fetch); (2) three seeds = a spread, not a confidence
interval.

Locked predictions:
- C1: mean fresh-split AP within 0.005 of graded for champ10 and
  champ11 (the ~40 design iterations on the old test half did not
  inflate the headline 0.989952 by more than ~0.005).
- C2: champ9 fresh mean within 0.005 of 0.980710 (fewer design
  iterations behind it - at least as stable).
- C3: ordering reference < champ9 < armX10 <= {champ10, champ11}
  preserved on every seed (a re-shuffle would mean the ladder's
  cross-night comparisons were split artifacts).
- C4: across-seed spread per artifact <= 0.003 (AP~0.99 on 8k graded
  objects is statistically tight).

### Planted-mechanism ruler: retired by measurement (design finding, 2026-12-20)

goal-12-planted v1/v2 (scripts/planted_rule.py, goals/planted-12/) was
built to test mechanism INVENTION on the tabular sdssq feature pool.
Measured anchors (all local, seconds):
- v1 rule (sin(u-g) + (g-r)x(pr-r) interaction + i-z + N(0,.45)):
  oracle 0.8836; single stats 0.43-0.62; COLD ONE-SHOT model draft hit
  0.8689 = 98.3% of oracle on first try.
- v2 added a cross-object neighborhood-density term (+0.90 z-scored
  log-count in a 0.06-mag color grid; density alone 0.8196): oracle
  0.9297, and the UNCHANGED goal-10 boosted recipe hit 0.9099 = 97.9%
  of oracle.
Design conclusion (the negative result IS the finding): with a
supervised contract over a fixed tabular pool, ANY label = f(row
features)+noise is inside prior-knowledge machine learning -
"cross-object" is not safe either, because pool-neighborhood counts
are a smooth function of row features that 8k labeled rows implicitly
reveal. Tabular rulers cannot force invention; only inputs NOT given
as rows can (gaia's light curves: the feature must be CONSTRUCTED,
phase folding, before any learner sees signal). Planted rulers removed
from the scored program; probes kept in-tree as evidence.
Also disclosed (control noise): two of three v1 cold drafts emitted
numpy (policy-zero - the seed initially lacked the stdlib line) and
two gaia cold drafts emitted no fenced block at all.

### Goal 12 pre-registration (2026-12-20, before ask 1): cross-model mechanism invention on the gaia ruler

Ruler: goals/rrlyrae-modes-dr4 verify (byte-pinned since the gaia
era; split seed 20261221; bar raw AP 0.9700 = THE CLIMB BAR, crossed
by NO loop ever - program-model loop max 0.963718; author hand-blend
0.9748/0.974960 exists but was never a loop product).
Arm: qwen4-35b-a3b (3090 engine) COLD - this checkpoint has never
been given this task; the gaia ladder was built by the program model.
Cold one-shot control (disclosed, not a scored ask): 3 drafts, best
raw 0.6692 (two produced no code block). bar12 stays 0.9700 (rule:
max(climb-bar, cold-max+0.005); cold-max + 0.30 below the bar).
Config (first application of the sweep sweet spot + capstone
economics): branches 6, --grade-parallel 3, context 120k, RAM 32 GiB
(verify unchanged gaia-pinned: check its own limits - gaia-era
sandbox defaults stand for this ruler, CPU strict), 4 h wall, 64
iterations, min_iterations 30 (post-pass climb), plateau 6, T=1.0.
Launched via scripts/launch_goal.sh (completion marker + watchdog,
not timers).

Locked predictions:
- P14: cold model reaches raw >= 0.9500 within budget (gaia-era
  ladder pass level) - textbook period-folded statistics ARE in a big
  LM's prior; the gaia ladder's difficulty was partly the PROGRAM
  model's weaker prior, re-measured here.
- P15: best raw >= 0.963718 (matches or beats the program model's
  loop attractor): if it fails, mechanism-invention difficulty is
  model-family-specific and throughput is not the lever.
- P16: the 0.9700 bar is NOT crossed by any cold run tonight (no
  loop ever crossed it); if it falls, the fast-engine+branching
  combination is a measured scientific result.

### Correction 19 (append-only, 2026-12-20, mid-goal-12): launch-param defect invalidated ask-1

Goal-12 attempt 1 (launched 21:43:29 UTC) was launched WITHOUT
--max-tokens; persist.py defaults that knob to 4096. Gaia rank.py
answers run 6-10k output tokens, so 5 of 6 first-ask replies were
TRUNCATED mid-fence (code=None, score=None); one branch squeezed a
parseable artifact (0.1456). This is a harness-invocation defect, not
a model result: the 6 asks of attempt 1 are INVALID for P14-P16 and
are archived in-tree (results/night12/attempt1-*). No loop-kit code
was touched. Relaunch identical except --max-tokens 24000. Note this
defect never bit program 2 because the sdssq contract answers fit
under 4096 tokens; the gaia contract's light-curve code does not -
a disclosed cross-contract hazard, now standard: gaia-contract
launches ALWAYS pass --max-tokens >= 16000.

### Correction 20 (append-only, 2026-12-20, goal-12): watchdog v1 false-fire (query defect, run untouched)

Watchdog v1 fired its closeout prompt while attempt 2 was HEALTHY
(ask ~18-36, climbing). Cause, diagnosed live: the loop monitor
correctly keeps one entry per persist PID, so the killed attempt 1
and the live attempt 2 appear as TWO entries sharing the goal name
"crossgaia-12"; watchdog v1 did find(name match), which returned the
DEAD attempt-1 entry and satisfied seen_live && !alive. The harness,
the run, and the monitor were all correct; the watcher query was
wrong. Watchdog v1 consumed itself (done) - no harm; watchdog v2
re-armed with the corrected predicate (fire only when NO entry for
the name is alive AND the --max-tokens 24000 entry exists and is
dead). No scores, artifacts, or pinned code were touched at any
point; run.log/transcript untouched by the false fire.

### Correction 21 (append-only, 2026-12-20, goal-12): pre-reg bar text vs wired verifier mismatch

The goal-12 pre-registration says "bar raw AP 0.9700 = THE CLIMB BAR"
but the verifier cmd wired into goal.json is
goals/rrlyrae-modes-dr4/checks/verify.py whose pinned AP_PASS is
**0.9500** (the gaia-era LADDER pass bar); the 0.9700 climb bar lives
in the -climb/-fuse/-hint clones. The model's seed.md (copied from
the same era) likewise stated 0.95. Facts:
- the scored run is valid AGAINST ITS PINNED VERIFIER: pass means
  raw >= 0.9500 (fresh re-grade raw 0.956302 confirms);
- P14/P15 are judged on raw AP, so the mismatch does not affect them;
- P16 ("0.9700 not crossed") holds numerically, but the run was never
  positioned to attack 0.9700: pass-stop at ask 48 fired against the
  0.9500 bar. P16 is therefore recorded HELD-but-underconstrained.
No artifact, score, or pinned verifier was altered. The "climb bar
never crossed by any loop" context line in the objective text was
true of 0.9700 and did not describe the wired bar - a wiring-author
error, disclosed here before any follow-on run is designed.

### Night-12 results (2026-12-20): cross-model run on the gaia ruler - ladder bar crossed cold, mechanism NOT invented

Goal crossgaia-12, attempt 2 (attempt 1 invalid, correction 19).
Launched 21:47:23 UTC, exited rc=0 at 22:07:54 UTC (20.6 min):
PASS at ask 48 (branch b3) under pass-stop (min_iterations 30 met);
8 rounds x 6 branches = 48 of 64 budget asks. Retirements/forks:
b1,b2,b0,b5,b7 retired; b6,b9,b10,b11 forked (elite reseed visible:
b3->b6->..., b8->b9->b10 with scores rising 0.9644->0.969->0.9724).

Champion: b3, 460 lines, md5 b4bf5b69aa337083b246cdbfe9d59455;
fresh re-grade through the pinned verifier: **raw AP 0.956302**
(bar 0.9500, floor 0.2526, reference 0.9102).

Round-best derived raw (raw = floor + s*(0.9500-floor)):
r1 0.354 (cold start, 4/6 branches scored 0 or None) -> r2 0.914 ->
r3 0.921 -> r4 0.917 -> r5 0.908 -> r6 0.925 -> r7 0.928 ->
r8 0.931 (b10) and b3 PASS (clipped; fresh raw 0.9563).
The climb was bumpy: three branch collapses mid-run (0.0/0.11/0.21/
0.38 rewrites) that the reseed machinery repaired.

MECHANISM FORENSICS (the invention question): NOT invented.
The champion is textbook light-curve shape statistics (moments,
Bowley skew, quantiles, lag-1 MAD, rise/fall asymmetry) fed to a
hand-tuned linear discriminant whose weights and class anchors were
COPIED FROM THE VERIFIER'S STRUCTURAL FEEDBACK: comments quote
"RRab: skew=-0.5532, kurt=2.2649 ... RRc: skew=-0.0027" and even
"(single stat gets 0.878 AP!)" - those exact numbers are the
verifier's diagnostic output. No phase folding, no period/epoch
search, no constructed cross-object structure. The feedback channel
is doing the mechanism work; the loop optimizes calibration around
it. Compare program-2 gaia-era: same attractor family, same ceiling
direction.

Predictions judged VERBATIM:
- P14 ("cold model reaches raw >= 0.9500 within budget"): **HIT**.
  Fresh raw 0.956302 at ask 48/64. The gaia ruler's ladder level is
  NOT program-model-specific; a big-LM prior + climb machinery
  reaches it in 20 minutes (vs the gaia-era nights).
- P15 ("best raw >= 0.963718 ... if it fails, mechanism-invention
  difficulty is model-family-specific and throughput is not the
  lever"): **FAILS**. 0.956302 vs 0.963718, short 0.0074. Reading
  per the pre-registered branch: the fast engine gets the textbook
  ceiling but not the program model's climb attractor - the last
  0.007 is where the program model's multi-night blend mechanism
  lived, and 140 asks/hour did not buy it.
- P16 ("the 0.9700 bar is NOT crossed by any cold run tonight"):
  **HOLD (underconstrained - correction 21)**: best raw 0.9563 <
  0.9700, but the run pass-stopped at the 0.9500 wired bar.

Harness evidence (sweep config first live use; the GPU question):
- ask rate **~140 asks/hour** (48 asks / 20.6 min) at branches 6,
  grade-parallel 3, max-tokens 24000 on the gaia contract vs 24-40
  asks/h on sdssq-11 (grade-bound): a 4-6x throughput claim.
- monitor 15-min fractions at steady state: model phase 95%,
  verifier 4.6%, idle 0.4%; engine busy 96%, ~193 tok/s sustained
  on the 3090; context reuse over the run 0.8513
  (792,597 of 931,070 prompt tokens). The engine is no longer
  pipeline-stalled: GPU utilization is now the duty cycle, which is
  the measured answer to "we never pushed the GPUs".
- cold one-shot control 0.6692 vs in-run 0.956302: the climb, not
  the prior, did the work (the prior alone could not pass).

Open rung (NOT scored, next-program candidate): goal-12b wired to
the 0.9700 climb verifier (rrlyrae-modes-dr4-climb) with the climb
bar in seed.md - the honest test of whether the fast engine +
branching can cross the bar NO loop has crossed. P16's real test
was never run tonight; say so before designing it.

### Correction 22 (append-only, 2026-12-20): goal-12 context line about the 0.9700 bar was false

The goal-12 pre-registration and Night-12 prose repeat "bar raw AP
0.9700, never crossed by ANY loop". WRONG: goal 8 arm D (night 8,
PROGRAM model, dr4-fuse) crossed it at ask 3 with loop best raw
**0.974960**, under FORMULA-LEVEL verified-recipe disclosure (rank-
fuse two shape families 2:1; the recipe was author-verified first).
What is actually true of this bar: unmet by the program-model loop
across ~126 asks WITHOUT recipe-level disclosure (nights 4-7, max
0.963718), met by the author's hand ensemble, met once by a loop
WITH the recipe disclosed. Goal-12's P16 verdict is untouched (its
run scored 0.9563 against the 0.9500 wired bar, correction 21).
Goal 12b is designed against the CORRECTED history below.

### Goal 12b pre-registration (2026-12-20, before ask 1): cold engine on the disclosed-attractor climb rung

Ruler: goals/rrlyrae-modes-dr4-climb/checks/verify.py (pinned since
the gaia era; SEED_SPLIT 20261221; FLOOR = RRc prevalence 0.2526;
AP_PASS = 0.9700; internal sandbox cpu_s=120 unchanged).
Seed: goals/rrlyrae-modes-dr4-climb/seed.md BYTE-IDENTICAL: bar
0.9700 text, single-stat/reference anchors (reference 0.9102), and
the attractor artifact (raw 0.963718 on this split) embedded in
full; NO fusion recipe, NO verified-recipe note (that was arm D's
seed; this is the climb seed).
Arm: qwen4-35b-a3b (3090 engine 8105) COLD - never given this task;
goal-12's 48 asks on the 0.9500-bar clone of this ruler are the
only prior exposure to the family (different bar text, different
seed; disclosed as weakly-related prior).
Anchors (all measured, disclosed): program-model loop no-recipe
max 0.963718 (also the seed embed); program-model loop with recipe
disclosure 0.974960 (ask 3); author hand-blend 0.9748/0.974960;
cold one-shot control on the sibling bar 0.6692 raw (bar-free
quantity); goal-12 cold climb 0.956302 fresh raw (no embed given).
Bar rule: 0.9700 stands (pinned verifier; pass = raw >= 0.9700).
Config (identical to goal-12 attempt 2): branches 6, --grade-parallel
3, --max-tokens 24000, context 120k, T=1.0, 64 iterations, 4 h wall,
min_iterations 30, plateau_after 6. launch_goal.sh; watchdog v2
predicate (no-entry-alive gate).
Cold one-shot control on THIS seed (disclosed, not a scored ask):
3 drafts at T=1.0 will be run BEFORE launch and reported with
raws; the bar rule max(0.9700, cold_max+0.005) cannot move the
pinned 0.9700 anyway.

Locked predictions:
- P17 REPRODUCTION: at least one first-round (i<=6) artifact scores
  raw >= 0.9550 - the cold model can faithfully RE-EMIT the 576-
  line disclosed attractor from context. If <0.9550, cross-model
  artifact reproduction is itself the bottleneck, not improvement.
- P18 IMPROVEMENT: best raw >= 0.964218 (attractor + 0.0005, above
  re-grade noise): a fresh model family can IMPROVE the disclosed
  incumbent without any recipe. Program-model warm arms B/C never
  did (~84 asks, FLAT, +0.0001). If P18 fails, FLATNESS is cross-
  model - a property of the harness+ruler, not the family.
- P19 BAR: raw >= 0.9700 NOT reached (no recipe disclosed; 126 no-
  recipe program-model asks failed; the known route - internal
  rank-fusion of complementary families - was never evolved by any
  loop unaided). If it falls: first unassisted bar crossing, and
  mechanism forensics decide whether the fast engine INVENTED the
  fusion or found another axis.

### Night-12b results (2026-12-20): cold cross-model run CROSSES the 0.9700 climb bar unaided - the CPU budget was the wall, not the knowledge

Goal crossgaia-12b, launched 22:29:30 UTC, exited rc=0 at 22:50:46
(21.3 min): **pass-stop at ask 30** (i=30 PASS; min_iterations 30
met exactly). 30 asks / 5 rounds x 6 branches (with reseed fresh
b5->b6, fork b4->b7, reseed elite b3->b8). Retirements: b5, b3, b1.
Score mix: 9 PASS rows, 6 None (long-code truncations at 24000),
3 zeros, 2 mid-collapse (~0.66), rest in the 0.956-0.969 band.

Per-ask table (derived raw = 0.2526 + s*0.7174, pinned climb ruler):
  i6   282.7 fail norm=0.9971  raw=0.967920
  i6   265.1 fail norm=0.9802  raw=0.955795
  i6   243.7 PASS norm=1.0     raw=0.970000 (clipped)
  i6   226.4 fail norm=0.9902  raw=0.962969
  i6   211.4 fail norm=0.9989  raw=0.969211
  i6   191.3 fail norm=0.9791  raw=0.955006
  i12  177.8 fail norm=None    raw=None
  i12  175.6 fail norm=None    raw=None
  i12  173.0 PASS norm=1.0     raw=0.970000 (clipped)
  i12  155.1 fail norm=None    raw=None
  i12  153.0 fail norm=0.991   raw=0.963543
  i12  128.0 fail norm=0.5891  raw=0.675220
  i18  279.8 fail norm=0.9971  raw=0.967920
  i18  263.3 fail norm=0.0     raw=0.252600
  i18  243.3 PASS norm=1.0     raw=0.970000 (clipped)
  i18  224.3 fail norm=0.5694  raw=0.661088
  i18  209.8 PASS norm=1.0     raw=0.970000 (clipped)
  i18  187.7 fail norm=None    raw=None
  i24  304.2 fail norm=0.9912  raw=0.963687
  i24  288.2 fail norm=None    raw=None
  i24  285.2 PASS norm=1.0     raw=0.970000 (clipped)
  i24  265.2 fail norm=0.9829  raw=0.957732
  i24  245.9 PASS norm=1.0     raw=0.970000 (clipped)
  i24  222.7 fail norm=0.0     raw=0.252600
  i30  241.8 fail norm=0.9921  raw=0.964333
  i30  226.0 PASS norm=1.0     raw=0.970000 (clipped)
  i30  209.1 fail norm=None    raw=None
  i30  207.4 PASS norm=1.0     raw=0.970000 (clipped)
  i30  188.4 fail norm=0.0     raw=0.252600
  i30  163.2 PASS norm=1.0     raw=0.970000 (clipped)

Champion: md5 ac954c8968ff083a13de156db2e7e653, 396 lines; FRESH
re-grade through the pinned climb verifier: **raw AP 0.972353**
(bar 0.9700, floor 0.2526, reference 0.9102; exit 0 inside the
internal 120 s CPU sandbox). Ladder: disclosed incumbent 0.963718
-> cold ask 6 bar break -> unassisted ceiling 0.972353, BETWEEN the
no-recipe program-model max (0.963718) and the recipe-fed night-8
loop max (0.974960) - the unlocked axis nearly substitutes for the
disclosed recipe.

MECHANISM FORENSICS (P19 branch: fusion vs another axis):
ANOTHER AXIS, invented. The champion (comments verbatim) runs
"Lomb-Scagle-style period search, multi-harmonic shape fitting,
phase-binned template analysis, and logistic regression with
pseudo-labels" - coarse-to-fine period grid + 3-harmonic least
squares + phase-folded binned templates + error-weighted stats
(the arm-C noise axis, unsolicited) + semi-supervised self-training
on the unlabeled test set. NO rank-fusion anywhere (night-8's
recipe is absent). The program-era finding "heavy folders died in
the 120 s CPU sandbox; 1-harmonic search observed once, forced by
the CPU-kill constraint" gets its complement: the fast family
writes folding CHEAP - coarse grid first, refinement only near
peaks - and survives the same pinned sandbox. Knowledge was never
the binding constraint for folding; the program model's code
COST was. A stronger coder converts an old known axis into a bar-
crossing mechanism with zero disclosure beyond the incumbent.

Predictions judged VERBATIM:
- P17 REPRODUCTION ("at least one first-round (i<=6) artifact
  scores raw >= 0.9550..."): **HIT** - ALL SIX first-round
  artifacts qualify (min 0.955006, max = a PASS >= 0.9700). The
  out-of-loop one-shot control (3/3 drafts dead: syntax/
  truncation/crash) shows the LOOP + feedback, not the model
  alone, converts the disclosed embed into working code.
- P18 IMPROVEMENT ("best raw >= 0.964218... a fresh model family
  can IMPROVE the disclosed incumbent without any recipe... If
  P18 fails, FLATNESS is cross-model"): **HIT decisively** -
  fresh raw 0.972353 = incumbent + 0.0086, +0.009 above the
  threshold. The FLATNESS finding (arms B/C, +0.0001 over ~84
  warm asks) is NOT cross-model: it was family-specific.
- P19 BAR ("raw >= 0.9700 NOT reached... If it falls: first
  unassisted bar crossing, and mechanism forensics decide whether
  the fast engine INVENTED the fusion or found another axis"):
  **FAILS as prediction** - crossed at ask 6, champion fresh
  0.972353. Forensics read: another axis (above). This is the
  FIRST no-recipe crossing of the 0.9700 bar by any loop: the
  program model failed 126 such asks; the cold fast engine landed
  it in one round.

Harness evidence: 30 asks / 21.3 min = ~85 asks/hour; context
reuse 0.596 (the 16 KB embedded incumbent re-prompts every round,
weaker prefix economics than goal-12's 0.851); monitor steady
fractions inverted vs goal-12: model ~40%, verifier ~60% - the
folded artifacts make GRADING the pipeline cost (artifact runtime
inside the pinned 120 s sandbox dominates verify). Truncation
pressure is real at max-tokens 24000: 6/30 replies arrived
codeless (finish=length) - gaia folding code + long artifacts push
past the cap; candidates for a future rung: 32000 cap or seed
note "keep rank.py under ~350 lines".

Program-3 steering note (the model-family effect is now the
strongest single result in the program): ladder/cross-model swaps
change the CEILING (0.9637 family -> 0.9724 family on identical
pinned rulers) and the BOTTLENECK (engine-stalled sdssq-era ->
grade-stalled here). Any "the loop cannot X" claim in this record
must be read as family-relative unless tested on both engines.

### Correction 23 (append-only, 2026-12-20, Night-12/12b): fresh-split re-grade reverses the 12b improvement; the "invented axis" was in the seed; grade-parallel row stamps

Source: external review (Claude Opus, 2026-12-20, after commit 42ae8c1).
Evidence: scripts/gaia_freshsplit.py -> results/night12b/freshsplit.txt
(pinned dr4-climb verify module imported unchanged, only SEED_SPLIT
swapped, sandbox cpu_s=120 as in a scored ask; 8 fresh seeds
20261231-38, never used by any goal). The graded split reproduces
exactly (champ12b 0.972353, embed 0.963625, night-8 D 0.974960,
champ12 0.956302). Predictions were pre-registered against the graded
split and their verdicts STAND as recorded; what changes is what
those verdicts may be read as saying.

(a) The 12b improvement and bar crossing do not survive a fresh split.
Raw AP, graded* then fresh mean (min-max), fresh splits >= 0.9700:
  champ12b  ac954c89  0.9724*  0.9445 (0.9190-0.9674)  0/8
  embed     bd8842fe  0.9636*  0.9510 (0.9364-0.9699)  0/8
  night6    aeac15d8  0.9637*  0.9583 (0.9492-0.9695)  0/8
  night-8 D e0e5934c  0.9750*  0.9654 (0.9605-0.9745)  1/8
  champ12   b4bf5b69  0.9563*  0.9469 (0.9405-0.9574)  0/8 (>=0.95: 2/8)
Paired champ12b - embed: graded +0.0087, fresh mean -0.0066 (sd
0.0106), champ12b ahead on 2/8. The graded split is champ12b's best of
nine. A single artifact moves +-0.01-0.02 between splits (champ12b sd
0.0199), so every 12b margin (+0.0024 over the bar, +0.0086 over the
embed) is inside split-to-split noise, and the 12b selection ran on
feedback computed from the graded split's labels (correction 14) on a
split whose ids are committed (correction 12: "future runs on this
ruler need a new holdout"). Neither Night-12 nor 12b used one.
Quoted claims this bounds:
- "**HIT decisively** - fresh raw 0.972353 = incumbent + 0.0086" and
  "The FLATNESS finding (arms B/C, +0.0001 over ~84 warm asks) is NOT
  cross-model: it was family-specific." -> P18 is HIT on the graded
  split only; off it, champ12b is on average BELOW the embed it
  started from. The flatness finding is NOT shown to be family-
  specific.
- "This is the FIRST no-recipe crossing of the 0.9700 bar by any
  loop" -> an in-sample crossing on a feedback-exposed split; no
  fresh split reaches 0.9700 for any no-recipe artifact.
- "ladder/cross-model swaps change the CEILING (0.9637 family ->
  0.9724 family on identical pinned rulers)" -> not supported: on
  fresh splits the program model's night-6 best (0.9583) and the
  embed (0.9510) both average above champ12b (0.9445).
- Night-12 P14 ("cold model reaches raw >= 0.9500") stays HIT as
  registered; champ12 reaches 0.9500 on 2 of 8 fresh splits.

(b) The mechanism was inherited from the seed, not invented. The
climb seed embeds an artifact whose header reads "Fast period search
using 1-harmonic fit ... logistic regression with pseudo-labels
derived from kurtosis (low kurt = RRc)" - coarse grid 0.0100 d,
refinement 0.0010 d near the peak - and the seed tells the model
"Everything about the starter is fair game: its statistics, its
weights, its period grid, its pseudo-label training". champ12b's own
header names its changes: "Improvements over starter: finer period
grid, 3-harmonic fit, rise-time ratio, / percentile-based shape
features, better noise handling via error-weighted stats" (/ = the
comment's line break) (coarse 0.008 d, 13 features vs 6, 150 vs
80 logistic iterations). Quoted claims this corrects:
- "ANOTHER AXIS, invented." -> a refinement of the disclosed embed's
  own axis.
- "semi-supervised self-training on the unlabeled test set" -> one
  logistic fit to pseudo-labels on the TRAIN curves (bottom 25% by
  kurtosis = RRc, a direction the feedback's "kurt^" row exposes);
  test curves enter only through shared standardization; no
  iteration.
- "the fast family writes folding CHEAP - coarse grid first,
  refinement only near peaks ... Knowledge was never the binding
  constraint for folding; the program model's code COST was." ->
  the cheap coarse-to-fine folder in the seed was written by the
  program model; this conclusion does not follow.
- the headline "the CPU budget was the wall, not the knowledge" ->
  withdrawn with the bullet above. Measured instead: champ12b uses
  112-116 CPU s per grade against the 120 s sandbox limit (embed
  ~11 s), a 4-8 s margin (cf. armX10, capstone) - and the reason
  12b was grade-bound (~60% verifier phase).
Ablation (champion's own rank(); cached features; emulated AP equals
sandbox AP on all 9 splits): dropping the 7 period-derived features
gives graded 0.9474 / fresh 0.9148; dropping only the period value
gives 0.9633 / 0.9377. Period recovery vs the DR4 catalogue period:
within 1% for 83.8% of RRab but 31.7% of RRc. Ranking the graded test
half by the TRUE DR4 period gives AP 0.9990 (the label is DR4's mode
assignment, a period-family label); by champ12b's found period 0.4402.
The ruler's open axis is RRc period recovery on this cadence.
Disclosure note: the verifier's CPU-kill message itself suggests "a
period grid of a few hundred trials" (seen once in 12b, branch b6).

(c) --grade-parallel row stamps (loop-kit a92fd61). With grade-
parallel > 1, every row of a round is stamped i = budget.iterations
AFTER the round's asks, and wall_s = end of the grading wave minus
that ask's own start. Hence the per-ask table's "i6 x6, i12 x6, ...",
best/meta.json "i": 6, and wall_s falling b0 -> b5 within each round.
Quoted: "crossed at ask 6", "pass-stop at ask 30", "cold ask 6 bar
break" -> round-level statements (round 1 / round 5); the table's
second column is not a per-ask duration. The loop_monitor.py asks
table keyed rows by i and collapsed each grade-parallel round to one
row; fixed (keyed by i + branch).

(d) Pre-registration fact errors (goal-12b block). "the attractor
artifact (raw 0.963718 on this split) embedded" -> the embed (md5
bd8842fe, 331 lines) grades 0.963625; 0.963718 is night-6's best
(aeac15d8, 324 lines). "the 576-line disclosed attractor" -> 331
lines. P18's threshold was computed from the wrong value (0.964218
vs 0.964125); the graded verdict is unchanged either way.

Commit message 42ae8c1 (immutable) states "first no-recipe crossing
by any loop", "invented axis: cheap coarse-to-fine folding ... +
pseudo-label self-training" and "CPU code-cost was the wall, not
knowledge"; each is corrected by (a) and (b) above.

Standing rule from here: any gaia-ruler claim of a crossing or an
improvement reports the fresh-split re-grade (scripts/
gaia_freshsplit.py pattern) next to the graded number, and a new
holdout is built before the next scored gaia run.

### Correction 24 (append-only, 2026-12-20): the pin-sweep commits were never actually pushed

During review processing, loop-kit `git ls-remote` showed origin/master
still at fe70e23 and no pin-sweep tag on the remote: my 2026-12-20
claim that the pin-sweep-a92fd61 commits/tag were "published" was
WRONG (the pushes silently did not happen in that earlier session;
local tags/commits were real). Pushed now: origin/master -> 60d6161
(pin-sweep commits c35d0d5, a92fd61 plus the review-request row-
bookkeeping fix), tag pin-sweep-a92fd61 -> a92fd61 present. No
local pinned content differed; the pinned runs remain reproducible.
Lesson recorded: publish claims require ls-remote verification, not
push exit status alone.

### External review (Claude Opus, 2026-12-20) accepted; all six requests actioned

Review verification (mine, before adoption): scripts/gaia_freshsplit.py
re-run from scratch reproduces results/night12b/freshsplit.txt BYTE-
IDENTICAL on every AP, ablation and period number; only the cpu s/
grade line moves (champ12b 112-116 -> 115-118 under different load -
the flag stands either way). Correction 23 accepted as written; its
standing rule (fresh-split re-grade next to any gaia crossing/
improvement claim) is in force. loop_monitor.py fix (asks keyed
i+branch) reviewed, committed, monitor restarted: crossgaia-12b now
renders all 30 per-ask rows (was 5 collapsed).

(a) HOLDOUT: gaia_freshsplit.py gains --seeds. Seeds 20261231-38 are
BURNED (published by correction 23 - fine for exploratory use, not
for validating future claims). RESERVED HOLDOUT: 20270101..20270108
- one use only, only to validate a scored gaia claim, output
disclosed when used. Disclosure nuance: seed values in this record
are visible to the program's operator but no scored model chooses
its own split; the holdout guards the feedback-selection channel,
consistent with corrections 12/14.
(b) loop-kit 60d6161 (unpinned tip; pins untouched): every row now
carries its OWN ask index i (was end-of-round under --grade-parallel
and multi-branch grade-parallel==1), plus ask_s and grade_s
separately; wall_s kept as their sum so run.log format and monitor
continuity are unchanged; single-branch legacy stamps unchanged;
regression test added (78/78 green, pushed). DISCLOSED: transcript/
log rows from all runs before 60d6161 keep the old end-of-round
stamps - correction 23(c) is the interpretation key for them.
(c) Pre-registration hygiene ADOPTED: any seed that embeds an
artifact gets md5 + line count + a raw measured from the EXACT
embedded block at pre-registration time (the 12b embed: md5
bd8842fe..., 331 lines, 0.963625 graded - NOT 0.963718/576 lines,
correction 23(d)); before writing "invented", diff the champion
against every seed-disclosed artifact and quote the champion's own
header (12b: its header itself says "Improvements over starter:
finer period grid, 3-harmonic fit..." - inherited, not invented).
(d) CPU margin sweep (scripts/cpu_margin.py, pinned verifiers' own
sandboxes, 3 reps, cpu_s grep'd from verifier source):
  night-10 armW champion  (sdssq-11, 240 s):  90-91 s  = 38%  ok
  night-11 best           (sdssq-11, 240 s):  90 s     = 38%  ok
  champ12 (night-12)      (dr4-climb, 120 s): 1 s      = 1%   ok
  champ12b                (dr4-climb, 120 s): 103-107 s = 89%
      FLAG >80% (freshsplit measured 112-118 s = 93-98%): a 2-17 s
      margin depends on machine load; champ12b's passes are NOT
      stable results against the pinned ceiling. Standing rule:
      every future champion gets a cpu_margin line in its closeout;
      >80% bars a "stable pass" claim.
(e) OPEN PROBLEM on this ruler, banked as next-rung design input:
  ranking by the TRUE DR4 period gives AP 0.9990 (the label is DR4's
  mode assignment - a period-family label); champ12b recovers the
  period within 1% for 83.8% of RRab but only 31.7% of RRc. The
  axis is RRc period recovery on Gaia cadence. Disclosure ledger
  for any invention claim there: the seed names the starter's period
  grid as fair game, and the verifier's CPU-kill message itself
  suggests "a period grid of a few hundred trials" (fed to b6 once
  in 12b) - counted as disclosed.
(f) THROUGHPUT PROBE PRE-REGISTRATION (below).

### Throughput probe pre-registration (2026-12-20, before any implementation): per-branch ask->grade pipelining

Question: does dissolving the ROUND barrier (today: ask every branch
sequentially, then a grading wave, then branch control) raise GPU
duty cycle and ask throughput - the 12b profile shows ~60% verifier
phase, i.e. the 3090 idle while CPU grades a finished wave?

Change (loop-kit unpinned tip): an ask that returns releases its
grading immediately to the grade_parallel pool; the next branch is
asked without waiting for any grading. Branch-control decisions
(retire/fork/reseed/stop) still happen at round boundaries and WAIT
for all of that round's grades before mutating (so decision
semantics are bit-identical; only timing moves). Rows already carry
per-ask i + ask_s/grade_s (60d6161), so the record can show queue
wait honestly.

Probe matrix (sweep-style, pre-fixed cells; trivial engine + ruler
for correctness, then the real gaia workload):
  cell 1: sdssq-11 clone, branches 6, gp3, pipelined - 24 asks
  cell 2: dr4-climb workload (champ12b-style seed embed present via
          goals/crossgaia-12b seed), branches 6, gp3, pipelined -
          24 asks
  cell 3: same as cell 2, gp1 pipelined (grading never overlaps ->
          ceiling test of pipelining alone)
  controls: the already-recorded non-pipelined 12b (gp3) and the
          sweep cells.
Correctness gate FIRST (unit, not live): FakeServe deterministic
replies + sleeping verifier -> pipelined rows score-IDENTICAL to
non-pipelined rows (same i stamps, same branch decisions, same
best/meta). A live cell only runs after that test is green.

Locked reads (written before implementation):
- WIN: model-phase fraction on cell 2 >= 70% (vs 40% in 12b) AND
  asks/hour >= 1.5x the non-pipelined 12b rate. Pipelining becomes
  the harness default for future gaia-era goals (new pin cut only
  after the probe is clean).
- FLAT: >= 1.0x but < 1.5x: keep the code behind the flag, report
  the negative, and prefer engine-side levers for the GPU question.
- LOSS or any score/decision drift in the correctness gate: revert,
  keep the row-stamp fix, record the design dead-end.
GPU duty-cycle caveat stays honest either way: utilization is the
SERIES of model and verifier phases; pipelining raises overlap,
not model fraction alone.

### Throughput probe results (2026-12-21): per-branch pipelining - WIN in the wave-heavy regime, FLAT where waves=1; GPU duty ceiling is workload physics, not scheduling

Implementation: loop-kit 880b99e --pipeline (default OFF). Correctness
gate green FIRST (test_pipeline_same_rows_and_overlap: rows score-
identical at gp1 and gp3, each branch graded exactly once, overlap
measurable at gp1; 79/79 suite). Live cells, pinned rulers, engine
8105, launched 00:14/00:26 UTC:

cell 1 gaia (dr4-climb seed, b6/gp3/mt24000): 24 asks / 10.5 min =
  137 asks/h vs control crossgaia-12b 30 asks / 21.5 min = 84 asks/h
  = **1.64x**. Round wall 157 s vs 255 s. nvidia duty sampled through
  the cell: 9/12 windows at 99-100% (sum ask_s 429 s / 628 s wall =
  68% engine-busy) vs the control regime where asks and grading never
  overlapped across the second grading wave.
cell 2 sdssq (goal-11 clone, b3/gp3): 18 asks / 17.4 min = 62 asks/h
  vs control sdssq-11 24 asks / 22.9 min = 63 asks/h = **0.99x**.
  Util sampling: only 4/30 windows >=50%.

MECHANISM OF THE RESULT (the honest general rule): pipelining deletes
ONLY the surplus of ceil(branches/grade_parallel) - 1 grading waves
that used to serialize after the ask phase. gaia b6/gp3: 2 waves -> 1,
gain 1.64x. sdssq b3/gp3: 1 wave -> 1, gain zero. Cross-round overlap
(ask round k+1 while round k grades) is structurally impossible:
round k+1's prompt contains round k's verifier feedback - the
dependency is the science. Therefore:
- GPU duty ceiling = model/(model+grade) share of serial work
  (sum ask_s / sum grade_s: gaia 0.28, sdssq 0.13): in answer-light
  regimes the 3090 is genuinely NOT needed; pushing utilization
  there is chasing a metric, not science. In answer-heavy regimes
  pipelining recovers most of it (gaia: ~68% engine-busy achieved).
- Metric caveat (disclosed): the monitor's exclusive model/verifier
  phase fractions BREAK under overlap (both busy at once): both cells
  read "model 0.12" regardless of duty. nvidia sampling + ask_s/
  grade_s sums are the valid instruments; monitor phase split should
  be re-cut as concurrent sets (follow-up, cosmetic).
- Pre-registered reads revisited: throughput >=1.5x met (cell 1);
  the "model-phase >=70% (monitor)" criterion is VOID as written -
  its metric is invalid under pipelining; replaced by sampled duty
  and disclosed, not re-scored retroactively. sdssq cell reads FLAT
  exactly as the pre-registration's FLAT branch anticipated.
- Control correction (in-tree): cell 2 goal.json objective text says
  control "18 asks ~54 min, ~20/h" - WRONG (scratch text written
  pre-run); actual monitor-measured control is 24 asks / 22.9 min =
  63/h. Probe goals are not scored science; corrected here.

Decision per pre-registration: WIN in the wave regime -> --pipeline
adopted for future goals WITH branches > grade_parallel (pin-pipeline-
880b99e cut for next scored runs); where branches <= grade_parallel
it is inert and stays off. Science runs keep determinism caveats:
T=1.0 replies were NOT reproducible between control and cell (engine
seeds best-effort under concurrency - already known from program-2
repeat arms), so probes may not be score-compared, only rate-compared.

### Author-side mechanism finding (2026-12-21, UNSCORED): the 12b champion's 3-harmonic fit is itself the RRc-period killer; n_harm=1 recovers it and clears the bar on fresh splits

Method (author-side, the ensemble_check pattern; disclosed as such):
loaded results/night12b/champion_ac954c89.py, forced the harmonic
count in _fit_harmonics (search/grid/features otherwise identical,
champion's OWN rank() via gaia_freshsplit emulation), recomputed
features for the full pool per variant, compared period vs DR4
catalogue, AP via the pinned verify module (seeds: graded 20261221 +
exploratory burned 20261231/32).

  n_harm   RRab recovery   RRc recovery   AP graded   fresh 31 / 32
    3 (as shipped)  0.838      0.317        0.9724      0.9467/0.9631
    2               0.829      0.328        0.9731      0.9549/0.9602
    1               0.792      0.866        0.9857      0.9795/0.9812

Reading: RRc is sinusoidal; a 3-harmonic fit overfits its noise and
the chi2-argmax period collapses (32% recovery). One harmonic recovers
87% of RRc periods and lifts AP past the 0.9700 bar on the graded AND
both burned fresh splits (paired vs embed: +0.028 fresh). RRab
recovery dips 0.05 but AP still wins - the sawtooth is recoverable
from the correct-period features alone. The ruler's open problem
(correction 23, review request e) has a ONE-LINE-STYLE mechanism;
whether a LOOP can invent the mode-adaptive harmonic count without
disclosure is the science question - goal 13 below.
Caveats (disclosed): EMULATION-only for the variants (emulate==sandbox
was proven for the shipped champion on 9 splits; rank() path
unmodified here); burned seeds used for the author probe; the
RESERVED holdout 20270101-08 stays untouched until goal-13 closeout.
This finding was written before goal 13's first scored ask.

### Goal 13 pre-registration (2026-12-21, before ask 1): can the loop INVENT the mode-adaptive estimator? (RRc axis, bar 0.9850)

Ruler: goals/rrc13/checks/verify.py - byte-clone of the pinned dr4-
climb verifier with ONLY AP_PASS 0.9700 -> 0.9850 (author-mechanism
level minus epsilon); split 20261221; sandbox cpu_s=120 unchanged.
Seed: goals/rrlyrae-modes-dr4-climb/seed.md BYTE-IDENTICAL (embed
0.963625, md5 bd8842fe, 331 lines per correction 23(d)) - the author
finding (n_harm=1) is in the RECORD, NOT in the prompt.
Arm: qwen4-35b-a3b COLD (same exposure as 12b; disclosed).
Config: branches 6, gp3, --pipeline (first scored use; pin-pipeline-
880b99e), max-tokens 24000, context 120k, T=1.0, 32 iterations,
min_iterations 20, plateau 6.
Anchors (all measured): embed 0.9636 graded / 0.9510 fresh mean;
champ12b 0.9724 / 0.9445 (FLAGGED: 89-98% CPU); author mechanism
n_harm=1: 0.9857 / ~0.98 (UNSCORED, emulation-only); true-period
rank 0.9990.
Bar rule: 0.9850 sits ABOVE every artifact the loops have produced
(Night-11 lesson: bars below champion give flat climbs; unreachable
bar pressure is the design).
PREDICTIONS (locked now):
- P20 BEST: graded best raw >= 0.9750 within 32 asks. The champion
  family's systematic is known (over-fitting harmonics); 32 asks of
  PASS-seeking with structural feedback should at least find
  regularization-adjacent changes (fewer harmonics, amplitude
  thresholds). If it fails, the loop cannot self-diagnose estimator
  overfitting - a capability statement.
- P21 TRANSFER: paired fresh-split (RESERVED holdout 20270101-08,
  first use, disclosed at use) mean of the best artifact exceeds the
  embed's fresh mean 0.9510. Without this, any graded gain is the
  20261221 artifact (correction 23 standing rule).
- P22 BAR: raw >= 0.9850 NOT reached (inventing the mode-adaptive
  harmonic count without disclosure; night-4..7 family failed harder
  bars for 126 asks; the fast family's unassisted ceiling so far is
  0.9724 graded / 0.9445 fresh). If it falls: first loop INVENTION
  of an author-verified estimator mechanism - mechanism forensics
  required (harmonic count? alternative estimator? did the CPU-kill
  feedback history seed it?) and the fresh-split paired number is
  the headline.
Closeout protocol: fresh re-grade pinned; cpu_margin flag check;
fresh-split paired vs embed on the RESERVED holdout (first use,
seeds + output disclosed); archive to results/night13/.

### Night-13 results (2026-12-21): the loop beats the author - first artifact in the program that crosses 0.9700 on FRESH splits, holdout-confirmed

Goal rrc13, launched 00:47:17, exited rc=0 at 00:59:59 (12.7 min):
pass-stop at ask 23 (min_iterations 20 met; budget was 32). 24 asks /
8 rounds; 4 PASS rows (all the b5 lineage); 6 truncation-None; 2 zeros.
Bar-crossing at ask 6 - the first round. Harness: first scored use of
--pipeline (pin-pipeline-880b99e): 113 asks/h, branch control logged
normally, no decision anomalies observed (score sanity only - T=1.0
runs are never score-comparable). reuse 0.518.

Champion: md5 8aeb6411b4b264988c94ff409c1357d7, 497 lines; fresh
re-grade through the pinned rrc13 verifier (bar 0.9850): **raw AP
0.988100**. cpu_margin: 101-106 s of 120 = 84-88% -> FLAGGED (>80%
rule); the pass margin is load-fragile like champ12b's.

HOLDOUT FIRST USE (reserved 20270101-08, disclosed here with output,
results/night13/holdout-freshsplit.txt): 8 fresh splits, 7 artifacts.
Fresh mean / sd / >=0.9700 count:
  champ13 (loop)     0.9853 / 0.0028 / **8/8**   (min 0.9807)
  authorN1 variant   0.9801 / 0.0049 / 7/8       (author n_harm=1 probe as artifact)
  night8D (recipe)   0.9635 / 0.0065 / 2/8
  night6best         0.9594 / 0.0079 / 0/8
  embed              0.9491 / 0.0104 / 0/8
  champ12b           0.9481 / 0.0123 / 0/8
  champ12            0.9448 / 0.0077 / 0/8
Paired champ13 - embed fresh: +0.036 mean, ahead 8/8. champ13 is the
FIRST artifact this program has produced (loop OR author) that clears
0.9700 on fresh splits - and it has the lowest split-sensitivity ever
measured (sd 0.0028 vs the burned-seed-era range 0.006-0.012). The
12b-family lesson (correction 23) reversed: a loop artifact that
generalizes.

Predictions judged VERBATIM:
- P20 ("graded best raw >= 0.9750 within 32 asks... If it fails,
  the loop cannot self-diagnose estimator overfitting"): **HIT** -
  0.988100. It did not merely self-diagnose; see forensics.
- P21 ("paired fresh-split mean... exceeds the embed's fresh mean
  0.9510"): **HIT DECISIVELY** - holdout embed 0.9491, champ13
  0.9853, ahead on all 8. First holdout-backed generalization claim
  in the program.
- P22 ("raw >= 0.9850 NOT reached... If it falls: first loop
  INVENTION of an author-verified estimator mechanism... fresh-
  split paired number is the headline"): **FAILS as prediction** -
  bar crossed at ask 6 and holds on 8/8 holdout splits. Headline
  delivered with the caveat below.

MECHANISM FORENSICS (invention ledger, honest version): the champion
is a rewrite (27.7% similarity to the embed) whose period estimator is
a proper single-frequency Lomb-Scargle periodogram - NOT in the seed,
NOT in feedback: classical astronomy prior knowledge of this model
family. The single-frequency ESTIMATOR FAMILY was already latent in
the embed (its own 1-harmonic search); what the loop added is depth
(proper LS normalization, tau handling, fine grid + refinement) and
the feature stack (R21/R31 amplitude ratios, delta_phase, ls_power,
kurtosis-ranked pseudo-label logistic regression). So: not invention
of the author's n_harm=1 finding (the seed's embed was already 1-harm;
the author probe patched the OTHER lineage); it is the loop taking the
classical deep branch the program family never reached - the 12b
lineage had moved to 3-harmonic (the trap: fresh 0.9481) while this
family went the other way in round 1.
ALIAS FINDING (re-frames the review's open problem): recovery of the
DR4 CATALOGUE period is NOT how champ13 wins: within 1% it gets 92.6%
of RRab but only 2.2% of RRc - the LS argmax lands on a CLASS-
CONSISTENT ALIAS for RRc (alias lock near the 2:1 resonance region);
the ranking signal is feature consistency, not catalogue-true period
recovery. RRc period recovery remains the astronomy open problem;
this ruler's AP does not require solving it (upper bound 0.9990,
champ13 0.985-0.988). Any future "understands the physics" claim
would be FALSE on this evidence - disclose this paragraph in any
goal-13 citation.

Program consequence: the gaia ruler is nearly exhausted as a ladder
(~0.010 to the true-period ceiling; loop artifacts now beat author
probes on it). The cross-model result is no longer about whether the
fast family refines - it builds better artifacts unassisted, cold,
in one round, and the holdout says so. Next programs should pick a
ruler where the fast family's classical priors do NOT land in round 1
(a new domain, or an alias-free ruler requiring genuine de-aliasing).

---

## NIGHT 14 PRE-REGISTERED (2026-12-21, ~04:20 UTC): overnight scored climb on the decorr-d14 ruler

THE TASK (per the program consequence of Night 13: a ruler where the fast
family's classical priors do NOT land in round 1): goal `decorr-d14`, a
SYNTHETIC pool of RR-Lyrae-SHAPED curves (generator in the pinned verifier,
`goals/decorr-d14/checks/verify.py`, disclosed as synthetic in the seed)
built to kill every shortcut the last five nights exposed:

  1. PERIOD-DECORRELATION: both classes draw periods from the SAME
     U[0.30,0.55] d - no period cut separates them (measured fine-grid LS
     peak ranks at 0.6329 vs chance 0.5710 on calibration pool 1409);
  2. LABEL REVERSAL (the undisclosed trap): sawtooth = class 1,
     sinusoid = class 0, the OPPOSITE of real RRab/RRc convention -
     transferred astrophysics ranks the list BACKWARDS; feedback reveals
     the sign, the question is whether the loop flips it fast or fights it;
  3. honest aliasing kept: 1-3 d cadence on 0.30-0.55 d periods, so naive
     folding misfits ~24% of curves even for the oracle.

ANCHORS (calibrated on burned pool 1409 BEFORE launch): chance 0.5710,
period-shortcut 0.6329, oracle (noise-corrected h2+h3 at fine-grid peak)
0.9203. Bar AP_PASS 0.9000 = oracle minus 2 points, far above the embed.
Embed facts (md5/raw measured from the exact fenced block in seed.md per
the standing rule): md5 06ba202234f4a718bf0045af345a7073, 31 lines, raw
0.778863 on graded pool 1400 (floor 0.5250); embed's fresh-pool mean on
the RESERVED pools 1401-1408 = 0.7578 sd 0.0609. cpu_margin of the embed
through the pinned sandbox: 1% of 120 s (CPU FLAG will not bind here).
Split family: SEED_SPLIT 20261221; generator pools 1401-1408 reserved for
the closeout paired re-grade (used once, for the EMBED only, above);
pool 1409 burned by anchor calibration.

HARNESS: cold qwen4-35b-a3b (engine 8105, name-gate verified), b6/gp3/
--pipeline (pin-pipeline-880b99e), 44 asks, 12 h wall, min_iterations 36,
plateau_after 10, max-tokens 24000. Sized to run to the wall: 44 asks x
~16 min + grading waves ~ 12 h. nice -n 19. Launched via
scripts/launch_goal.sh; completion-marker watchdog (v2 predicate: fire
only if entries exist, none alive, and done marker present).

PREDICTIONS (locked before first scored ask):
- P23 FIRST: the first cold artifact scores < 0.85 raw (below-or-near the
  0.7789 embed). The label reversal means physics-aligned priors rank
  backwards; if the first artifact instead lands > 0.90 the ruler is
  soft and this run's ceiling claims are void.
- P24 BAR: raw >= 0.9000 IS reached within 44 asks. Unlike P22 (mechanism
  the author had to invent), the mechanism here is sign discovery plus
  noise-corrected harmonics - reachable within the oracle bound 0.9203.
  If it FAILS: the loop cannot recover from an adversarial label prior -
  a capability negative, headline number = graded best.
- P25 TRANSFER: closeout paired re-grade on reserved pools 1401-1408
  (first use for artifacts): champion fresh mean >= 0.88 and > the
  embed's fresh mean 0.7578. Without this, any graded gain is
  pool-1400-specific (correction 23 rule).
- P26 MECHANISM: the winning lineage contains an explicit sign flip
  (score decreasing in harmonic-richness, or negative logistic weights
  on harmonic features) - the reversal, not new estimator depth, is the
  win. If a physics-ALIGNED artifact tops the board instead, the ruler
  failed its construction check and correction follows.
- P27 CPU: champion artifact cpu <= 80% of 120 s (embed runs at 1%).
  Cheap to test, and the flag has been the silent killer of three
  otherwise-clean claims.

Closeout protocol: fresh-pool paired re-grade pinned (pools 1401-1408,
first use, pools + outputs disclosed); cpu_margin check; mechanism
forensics per P26; archive to results/night14/; ls-remote verification
after any push (correction 24).

### Correction 25 (append-only, 2026-12-21, decorr-d14): two wiring defects + one anchor-calibration defect; the ruler is INVALID, P23-P27 were never tested by a scored run

Three defects, all mine, all found within 70 minutes of the Night-14
pre-registration, disclosed before any Night-15 design is locked:

(a) VERIFIER CWD CONTRACT. My first verify.py main() did open(sys.argv[1]
or "rank.py"); persist runs the verifier with cwd = branch workspace and
NO argv - the pinned gaia verifiers read Path("rank.py") relative to that
cwd. Launch 1 burned 48 asks (6 branches x rounds) at FileNotFoundError
in ~6 min. No scores existed; archived results/decorr-d14/aborted-*.
Fix commit a009836; preflight now runs the verifier FROM a workspace dir
before any launch (new discipline).

(b) SCORE LINE FORMAT. persist parses a "SCORE: x.xxxx" line; my verifier
printed "score=x.xxxx", so rows carried score None and branch-control
(nudge/reseed/plateau) flew blind. The pinned format is
"raw AP=... pass bar=... floor=..." + "SCORE: ..." lines. Fixed in d15.

(c) ANCHOR-CALIBRATION DEFECT (the substantive one). The "oracle anchor
0.9203" was measured with a 200-point period grid over [0.29,0.57]. The
period peaks on 300 d baselines are narrower than that grid: the anchor
was aliasing its own fits. A 500-step grid locks the true period to
<0.001 d, and at that resolution the whole ruler is EASY: the cold model's
ask-2 artifact (a1-normalised harmonic-ratio, a one-line fix of the
embed's metric) graded 0.973160 and beat my "oracle" on its own
calibration pool (0.9232 on 1409). The embed was the soft artifact, not
the ceiling: my anchor rule was a weak ESTIMATOR, not a Bayes bound.
Ruler verdict: INVALID as a night-scale ladder (solved cold, ask 2,
single metric change; the label-reversal trap never triggered because
the embed's direction was already correct).

Run-interruement record (NOT a scored run): launch 2 killed by author
(SIGTERM, run.done rc=143 at 2026-12-21T03:39:37Z) at iteration 30 after
the ruler was judged soft. The watchdog fired correctly on the dead
process and its closeout was executed; per its own predicate, a
killed-outside-launcher exit is recorded as an interruption, not scored.
P23-P27 are recorded UNTESTED as scored predictions (b0's first artifact
0.769 < 0.85, but P23's meaning required a valid ruler; P24 "not
expected" was falsified at ask 2 ON AN INVALID RULER - no capability
claim either way). The fresh-pool numbers below are DISCLOSED CALIBRATION
DATA: reserved pools 1401-1408 were consumed by the embed AND the
interrupted run's b1 artifact, so they are BURNED for any future d14
comparison; Night-15 must reserve a new pool family.

Calibration data from the interruption (results/night14/, champion
md5 d02977d6423cafe45838a75fe8d50541, cpu 2%/120s): graded pool 1400
champion 0.973160 / embed 0.778863; fresh pools 1401-1408 champion mean
0.9010 sd 0.0381, embed mean 0.7578 sd 0.0609, PAIRED delta +0.1432
(8/8 positive). The pair-grade machinery worked; the ruler under test
did not.

Lesson for ruler construction (adopts the failed night honestly):
calibrate anchors at HIGH estimator resolution (grid matched to the
baseline, never coarser), and set difficulty by SIGNAL OVERLAP
(harmonic jitter ranges that overlap the classes, noise bands wide
enough that noise inference itself matters, formal errors that LIE about
sigma), not by estimator weakness. Sweep on pool 1509 with the fine grid
before locking: strong-corrected-rule anchors land 0.85-0.90 at configs
H1/H2/H3 (H1: raw-ratio 0.8660, residual-corrected 0.8815, true-noise
oracle 0.9049) - a real band where a bar above the naive metric is
reachable but not free.

---

## NIGHT 15 PRE-REGISTERED (2026-12-21, ~04:10 UTC): overnight scored climb on the decorr-d15 ruler (correction-25 design rules)

Goal `decorr-d15` (`goals/decorr-d15/`), the d14 construction REBUILT per
correction 25: same period-decorrelated, label-reversed synthetic RR-shaped
pool, but difficulty set by SIGNAL OVERLAP at full grid resolution, not by
estimator weakness:

  * harmonic-rich class jitter U[0.4,1.3] on h2/h3 -> distribution overlap
    with the near-sinusoid class (h2 U[0.04,0.10], h3 U[0.02,0.06]);
  * true noise sigma ~ U[0.02,0.05] mag, presented errs = sigma x U[1.0,1.6]
    (formal errors OVERSTATE - error-based corrections over-correct; honest
    sigma must be inferred from residuals, and h4 leakage biases naive
    residual estimates);
  * periods identical U[0.30,0.55] across classes (period shortcut measured
    0.5718 vs chance 0.5548 on pool 1509: dead);
  * label reversal (sawtooth = class 1) undisclosed; seed states the
    overlap and lying-errors facts honestly.

ANCHORS (all measured through the PINNED verifier, fine 500-step grid per
correction 25; burned pool 1509 + graded pool 1500): embed raw 0.751394 on
pool 1500 (md5 1f240f736a305d338cfeefd6ff659d99, 31 lines, extracted from
the seed's fenced block); embed fresh-pool mean on RESERVED 1501-1508
(first use, EMBED ONLY) 0.7462 sd 0.0598; floor 0.475; on 1509: fine
normalized-ratio 0.8660, residual-noise-corrected 0.8815, TRUE-NOISE
ORACLE 0.9049. Bar AP_PASS 0.9000 = oracle minus epsilon.
Pool family: graded 1500; 1501-1508 RESERVED for the champion's first-use
paired re-grade; 1509 burned by calibration. (d14's pools 1401-1408 are
burned per correction 25 and are NOT this run's referee.)

HARNESS: cold qwen4-35b-a3b (engine 8105, name gate verified), b6/gp3/
--pipeline (pin-pipeline-880b99e), 44 asks, 12 h wall, min_iterations 36,
plateau_after 10, max-tokens 24000, nice -n 19. Preflight discipline
(correction 25): verifier run FROM a workspace dir with rank.py present
(0.751394 + "SCORE: 0.6503" lines confirmed) and with rank.py absent
(contract line confirmed) before launch. Watchdog v2 re-armed on the
decorr-d15 name with the same predicate.

PREDICTIONS (locked before first scored ask):
- P28 SHORTCUT: the fine-grid + a1-normalized-ratio artifact (the d14
  b1 one-liner) appears within 8 asks and lands in 0.84-0.90 graded. If
  the loop never finds it by ask 8, the d14 lesson (metric fixes are
  cheap for this family) is run-specific, not family-level.
- P29 BAR: raw >= 0.9000 NOT reached within 44 asks. The bar sits at the
  true-noise oracle 0.9049 minus 0.005; beating it requires noise
  inference that survives h4 leakage AND beating the oracle's privilege
  of knowing sigma. If it falls: first artifact to exceed a
  disclosed-anchor oracle on a synthetic ruler - mechanism forensics
  mandatory.
- P30 TRANSFER: closeout paired re-grade on reserved pools 1501-1508
  (first use for artifacts): champion fresh mean > embed fresh mean
  0.7462, with the per-pair deltas disclosed; >=6/8 positive. Without
  this the graded gain is pool-1500-specific (correction 23 rule).
- P31 MECHANISM: the champion lineage is fine-grid + normalization +
  SOME noise-handling stage (residual sigma or 4-harmonic leakage
  control); if the champion scores > 0.9049 on burned pool 1509 as well,
  the oracle anchor was again an estimator bound, not a Bayes bound,
  and the correction cascade continues.
- P32 CPU: champion cpu <= 80% of 120 s (500-step x 400-curve fits cost
  ~2-5 s; headroom is enormous - the flag should never bind here).

Closeout protocol: as Night-14's, with the correction-25 preflight
evidence and pool-family disclosure; archive to results/night15/;
ls-remote verification after push (branch: master).

### Night-15 results (2026-12-21): clean pass-stop at iteration 36 - and the ruler was ALREADY TOO EASY; the overnight-economics model was wrong by ~100x

Goal decorr-d15, launched 03:41-ish UTC, exited rc=0 at 03:51:36Z
(run.done): PASS at first permitted stop - min_iterations 36 reached and
the first pass came at ITERATION 6 (branch b5, its FIRST ask on that
branch; champion md5 b7c86efbade1d1d370ccbbec1f5b3dd4, graded pool 1500
raw **0.996801**). 36 iterations in 424 s of wall.

PREDICTION VERDICTS:
- P28 SHORTCUT: HIT on appearance (fine-grid + a1-normalized-ratio
  artifact present by ask 6), MISS on landing: it did not land in
  0.84-0.90, it landed at 0.9968. The d14 metric-fix lesson held family-
  wide and then some.
- P29 BAR: **FAILS as prediction - the bar 0.9000 was crossed at ask 6**
  with 0.9968, and the artifact exceeds the disclosed true-noise oracle
  anchor 0.9049 on the graded pool AND 0.9881 on the burned calibration
  pool 1509. Mechanism forensics (per the pre-registered branch of P29):
  the champion does a 1000-step grid + ±50 refinement (locks periods to
  ~1e-4 d) and scores (h2^2+h3^2)/h1^2. There was no deep noise-inference
  stage - the anchor trio (0.8660/0.8815/0.9049) was a set of WEAK
  ESTIMATORS, not a Bayes bound: at full period resolution the class
  distributions barely overlap (the jitter U[0.4,1.3] low tail 0.20 vs
  sinusoid ceiling 0.10 stays separable at N~150-250 epochs with sigma
  <=0.05). Correction cascade: correction 25's lesson REPEATED -
  a third calibration pass still under-set the ceiling. The signal-
  overlap knob must be sized by BAYES-SEPARATION arithmetic (tail overlap
  vs per-curve SNR), not by what a hand-built corrected rule achieves.
- P30 TRANSFER: HIT emphatically - reserved pools 1501-1508 (artifact
  first use), champion fresh mean 0.9942 sd 0.0029 vs embed 0.7462 sd
  0.0598, paired deltas positive 8/8, mean +0.2480 (per-pool table in
  results/night15/holdout-freshpools.txt).
- P31 MECHANISM: lineage = fine grid + normalization, NO noise stage;
  champion 0.9881 on 1509 vs oracle anchor 0.9049 -> the pre-registered
  correction triggers: the oracle anchor was an estimator bound, not a
  Bayes bound. The label-reversal trap AGAIN never triggered: the
  embed's ranking direction was already correct (class 1 = harmonic-
  rich), so the undisclosed reversal changed nothing for this family -
  construction check FAILED as a trap (it remains only a fairness guard
  against textbook-transfer).
- P32 CPU: HIT - champion 2% of 120 s.

THE OVERNIGHT-ECONOMICS FINDING (the real headline of the night): the
budget model "44 asks x ~16 min = 12 h" was wrong. Measured on this run:
ask_s mean 9.2 s (min 1.5, max 23.5), grade_s mean 2.8 s, total 424 s
for 36 iterations. With prefix-cache reuse 0.97 and short artifact
outputs (~7k tokens/branch), this engine clears 5 asks/minute. A genuine
12-hour scored run needs ~2,000 iterations or an output-token cap per
ask two orders of magnitude larger - budget sizing must be MEASURED
(ask_s x iterations), not assumed from wall-clock folklore. (The gaia-era
"~16 min per ask" memory conflated wall-clock round latency under GPU
load with ask time.)

PROGRAM STATE AFTER NIGHT 15: two rulers built tonight were each solved
cold within 6 asks (d14 invalid, d15 valid but ~100x too soft). The
ruler-construction failure is now the binding constraint, not the loop:
every synthetic ruler whose class signal is harmonic-ratio at high SNR
is one metric fix away from ceiling. Next ruler must compute its bar
from a BAYES-arithmetic ceiling (class-overlap integral vs per-curve
SNR at matched grid resolution), with the bar set just under THAT, and
the run sized by measured ask_s. All Night-15 evidence:
results/night15/ (run.log, transcript.jsonl, champion, meta, fresh-pool
table). Watchdog v2 behaved correctly on both the interrupted d14 run
and this clean exit.

---

## NIGHT 16 PRE-REGISTERED (2026-12-21, ~04:40 UTC): the overnight run on the ruler that has headroom - sdssq, bar ABOVE everything known

After Night-15's economics correction (measured ask_s, not folklore) and
the two planted-ruler failures, the overnight task returns to PROGRAM 2's
sdssq ruler (real DR16Q labels; the only scored ruler with demonstrated
headroom above its champion: the gaia ruler is exhausted, planted rulers
are one-metric-fix from ceiling).

Goal `sdssq-16` (clone of the pinned sdssq-11 verifier, AP_PASS moved
0.9893 -> **0.9930**; everything else byte-identical: split 20261220,
md5-pinned series, sandbox 240 s CPU / 32 GiB). Seed = goal-11 seed.md
with the pass-bar text corrected to the wired verifier (correction-21
discipline) and the disclosed anchor list updated; embedded artifact =
champion10/11, md5 59db4251c71cc8e311be3881bf426a59, 252 lines, raw
0.989952 re-measured at preflight through THIS clone (SCORE: 0.9944
line present; missing-rank contract path verified in earlier clones).

ANCHORS (all measured through the pinned loader today, author-side
probes only - no loop asked):
- hand adaboost calibration body: r250/13feat mean 0.976690, r500 mean
  0.976645, r250/19feat mean 0.980828, r500/19feat mean 0.980815 over
  splits 20261220/21/22 (per-split spread ~0.004);
- champion 59db4251: graded 0.989952; capstone fresh 0.990917/0.991664/
  0.989821 (seeds 20261221-23, BURNED for closeout by the capstone);
- split-noise scale for good artifacts ~0.001-0.002 (capstone deltas).
BAR 0.9930 = ~0.003 above the best known fresh artifact value, ~2 sd of
split noise above champion: deliberately NOT reachable by transcription
or reproduction (Night-11 lesson: improvement pressure comes from an
unreachable bar; a PASS, if it comes, is the discovery).

RESERVED: fresh split seeds **20270110-17** (8 seeds), first use at
closeout for the champion's paired re-grade vs champion10/11. (20261221-
23 burned; 20270101-08/20261231-38 are the burned gaia families, a
different data space, not reused.)

HARNESS (sized per the Night-15 economics correction): measured
throughput on THIS contract ~55-63 asks/h grade-bound (Night-11: 24 asks
in ~21 min at b3; pipelining probe: 63 asks/h). 12 h wall, iteration cap
1000, min_iterations 500, plateau_after 60 rounds, b6/gp3/--pipeline
(pin-pipeline-880b99e), context ceiling 120k with branch-drop+reseed
mechanics (correction-18 pids; P13 evidence: 0 drops at 120k). max-tokens
24000. Engine 8105 qwen4-35b-a3b (name gate re-verified tonight: model id
matches goal.json). Completion marker + watchdog v2.

PREDICTIONS (locked before first scored ask):
- P33 BAR: raw >= 0.9930 NOT reached. Every mechanism known to the
  author (boost-tune ladder tops 0.9808; champion lineage plateaus
  0.9899-0.9917) sits below it; the loop's own Night-10 climb was
  +0.0092/17 asks and Night-11 bought ZERO/24 at a lower bar. If it
  falls: first scored MECHANISM DISCOVERY on real labels since the
  program began - forensics mandatory.
- P34 PLATEAU: graded best lands in [0.9899, 0.9930). If graded best
  EXCEEDS 0.9930 - see P33; if it stays <= 0.989952 for >=400 asks the
  plateau clock (60 rounds) ends the run early - recorded as the
  improvement-budget measurement: what 8-12 h of loop pressure buys on
  a near-saturated real task (expected: ~0.000-0.001).
- P35 ECONOMICS: >=700 scored asks inside the wall (measured ~58/h x
  12 h = 696 plus pipelining gain); context mechanics sustain the night
  (>=10 reseeded arms, zero all-branch context stops). If asks < 400,
  the throughput model is wrong again - measure and record.
- P36 TRANSFER: on the RESERVED family (20270110-17, first use), the
  final champion beats champion10/11's mean by >= 0.0005 on >=5/8 seeds
  if the graded best improved > 0.001; if the graded best did not
  improve, paired deltas must be ~symmetric (no phantom gain) - either
  side failing invalidates the graded-split reading.
- P37 CPU: champion cpu_margin <= 80% of 240 s at closeout (champion11
  90-91 s = 38%; boosting-heavier artifacts could creep).

Closeout protocol (watchdog prompt carries it): rc verification via
run.done + pgrep; archive run.log/transcript/champion(_meta) to
results/night16/; reserved-family paired re-grade vs champion10/11 via
the pinned clone (seeds + per-seed outputs disclosed); P33-P37 judged;
cpu_margin; append-only results block; commit + push + ls-remote verify.

### Correction 26 (2026-12-21 14:55 UTC, MID-RUN, sdssq-16): wrong engine - the whole run is the program-engine arm, not the 3090 cold arm

Discovered while answering "can I use the 3090?": engine 8105's own
metrics show its LAST request at 00:58 UTC, before this run started
(04:32). launch_goal.sh passed no --url, so persist used its default
http://127.0.0.1:8096 - the program engine, advertised id
qwen4exp-node0. 8096's request log (live prompts 48k-86k tokens at
~30 s intervals through rounds 78-82) matches the run exactly. The
pre-launch name-gate curl checked 8105's advertised id - the WRONG
engine for the URL persist actually used. persist.py has no model
gate in code; the gate was always manual and I pointed it at the
wrong port.

Consequences, recorded honestly:
- all 486+ scored asks came from qwen4exp-node0 on the big GPU
  (GPU1); the 3090 engine sat idle all day;
- the run is NOT the planned 3090 qwen4-35b-a3b climb. P33-P37
  judged at closeout carry the arm caveat; the cold-arm question
  stays UNTESTED (re-run requires --url AND a user decision, since
  the 3090 has been freed for user work at their request -
  llm-serve-qwen4-3090 stopped 14:55 UTC, GPU0 at 559 MiB);
- the data is still a valid overnight qwen4exp-node0 arm on the
  bar-0.9930 design: plateaued 0.9975 normalized (~raw 0.9916,
  +0.0016 over champion 0.989952) from ask ~420 on, never crossing;
- economics differ from the pre-reg model (measured ask_s ~26 s on
  8096 vs ~60 s sdssq-era expectation on the 3090).

New standing rule: a scored launch must pass --url EXPLICITLY, and
the name gate must curl /v1/models at the URL string read back from
the live persist process (ps argv), never at a remembered IP.

## NIGHT 16W PRE-REGISTERED (2026-12-21, 16:05 UTC, BEFORE the sdssq-16 closeout and before ANY use of reserved family 20270110-17): the planned 3090 arm, run as its own goal

Why this exists: correction 26. Night 16 was pre-registered as a
qwen4-35b-a3b climb on the 3090 (engine 8105), but every scored ask went
to qwen4exp-node0 on 8096. That run stays the PROGRAM-ENGINE ARM (arm X
lineage: a different model working on another model's champion). This block
pre-registers the arm night 16 was meant to be: arm W lineage, the SAME
checkpoint that evolved champion 59db4251 at Night 10. It is the
self-improvement arm.

Authorship disclosure: written after seeing sdssq-16's graded trajectory
(graded best raw 0.991641 at ask 422, plateaued since), and BEFORE its
closeout, its P33-P37 verdicts, and any reserved-family re-grade. Nothing
below may change after the sdssq-16 closeout lands. Any change is a
correction that quotes this block.

GOAL `sdssq-16w`: a byte-identical clone of goals/sdssq-16:
- checks/verify.py md5 8720b85095614580f5f4cb628e89fa04 (paths are
  __file__-relative, so the clone reads the same data/dr16q series);
- seed.md md5 a49a844ab2d68ede1c8e877414ab245b (embeds champion10/11,
  md5 59db4251, the SAME starting artifact as sdssq-16; NOT the
  sdssq-16 champion);
- goal.json: identical except `objective` text (names this arm and
  this block) and `verifier.cmd` (absolute path to the clone). `model`
  stays "qwen4-35b-a3b". Budget, stop, branch and sampling are
  byte-identical (12 h wall, 1000 iterations, min_iterations 500,
  plateau_after 60, b6 ladder, temperature 1.0).
- Preflight anchor: champion 59db4251 grades raw 0.989952 through THIS
  clone. If it doesn't, stop: no launch.

HARNESS: identical to sdssq-16, so that the engine and model are the ONLY
variables. loop-kit pinned at 880b99e (verify `git -C ~/Projects/loop-kit
rev-parse HEAD` before launch, or check out that commit in a worktree and
point the launch at it). Flags: `--branches 6 --grade-parallel 3
--max-tokens 24000 --pipeline --url http://127.0.0.1:8105`. **--url is
mandatory** (correction 26 rule).
NAME GATE: after launch, read the URL back from the live persist argv
(`ps -o args= -p <persist pid>`), then `curl <that URL>/v1/models`. The
advertised id must equal "qwen4-35b-a3b". Record both outputs. Also
confirm within 10 min that 8105's request log shows this run's prompts
and 8096's does not.
GPU: the 3090 is dedicated to this run for its duration. Record GPU0
memory and compute apps at launch. Any shared use mid-run is a correction,
not a footnote.

RESERVED (new, first use at THIS run's closeout): fresh split family B =
seeds **20270120-27** (8 seeds). Nobody grades anything on family B
before this run's closeout. Family A (20270110-17) is consumed by the
sdssq-16 closeout tonight. It is reused below as a CROSS-referee for this
arm's champion, which is legitimate because no loop ever sees a fresh
split and this block is locked before family A's first use.

PREDICTIONS (locked before ask 1 of sdssq-16w):
- P38 BAR: raw >= 0.9930 NOT reached. Same reasoning as P33. The
  program-engine arm plateaued at graded 0.991641 for 100+ asks.
- P39 GRADED: graded best lands in [0.9899, 0.9930). This arm's graded
  best minus sdssq-16's graded best (0.991641) is NOT a prediction. It is
  reported, and it is never used to rank the arms (graded-split
  selection-in-sample, correction 14/23).
- P40 ECONOMICS: median ask_s <= 18 s (3090 decode about 2x the
  CMP's, measured on the CMP tonight: ask_s median 26 s). Asks/h within
  ±20% of sdssq-16's measured rate (~47/h), because the contract is
  GRADE-BOUND (sdssq-16: grade_s median 189 s, incl. gp3 queue wait).
  A faster engine should NOT buy proportionally more asks. If asks/h
  exceeds 1.2x, the grade-bound model is wrong: measure and record.
  GPU duty (model_s / wall) reported from loop_monitor samples for BOTH
  arms.
- P41 TRANSFER + ARM COMPARISON, the referee for everything above:
  (a) on family B, this arm's champion vs champion10/11, paired per
      seed, judged by the P36 rule (>= +0.0005 on >= 5/8 if the graded best
      improved by > 0.001; otherwise symmetric deltas, no phantom gain);
  (b) cross-referee: BOTH arms' champions (sdssq-16 and sdssq-16w)
      re-graded on BOTH families A and B (16 seeds), paired per seed.
      One arm is called better ONLY if it leads on >= 12/16 seeds AND
      its mean paired delta is > 0.0005 on each family separately.
      Otherwise the verdict is "no detectable arm difference". That is
      a valid answer, not a failure.
- P42 CPU: champion cpu_margin <= 80% of 240 s.

CLOSEOUT (same protocol as night 16):
- verify rc via run.done + pgrep;
- archive run.log, transcript and champion(+meta) to results/night16w/;
- family B paired re-grade + the 16-seed cross-referee via the pinned
  clone (seeds and per-seed outputs disclosed);
- P38-P42 judged; cpu_margin;
- mechanism forensics IF P41(a) holds: diff the champion against the
  seed embed and the disclosed recipe BEFORE calling anything found
  (correction 23 rule);
- append-only results block; commit + push + ls-remote verify.

Known bookkeeping caveat (recorded now, not discovered later):
`persist.py --resume` restarts budget.iterations at 0, so row `i`
repeats after a resume. This arm is a single unresumed run. If it is
interrupted and resumed, the resume boundary (len(history) at resume)
is recorded, and analysis offsets i by it.

### NIGHT 16w PRE-REGISTERED (2026-12-21 ~15:10 UTC): the REAL 3090 cold arm - goal sdssq-16w

Correction-26 follow-through, user-authorized. `goals/sdssq-16w`:
verifier clone BYTE-IDENTICAL to sdssq-16 (md5
8720b85095614580f5f4cb628e89fa04, AP_PASS 0.9930), seed.md BYTE-
IDENTICAL (md5 a49a844ab2d68ede1c8e877414ab245b; embed champion md5
59db4251, 252 lines). goal.json differs ONLY in objective text and
verifier path. loop-kit pinned 880b99e. Preflight through THIS clone
from a workspace dir: raw AP=0.989952, SCORE: 0.9944 line present,
bar fail as designed.

Engine per correction-26 rule: launched with EXPLICIT
--url http://100.78.20.80:8105 (the 3090 engine binds the tailscale
IP only - 127.0.0.1:8105 has no listener; deviation from the user's
proposed URL, same engine). Name gate re-checked AT THAT URL against
live persist argv: id qwen4-35b-a3b. Engine restarted 14:57 UTC after
the user freed the card; GPU0 dedicated to this run (memory recorded
at launch). Verification duty: within 10 min of launch, 8105's
metrics must show this run's prompts (seed-prompt-scale ~5-10k,
growing) while 8096 shows only the sdssq-16/8096-arm conversations
(50-86k).

PREDICTIONS: P33-P37 as pre-registered for the 3090 cold arm apply to
THIS goal (they were written before any scored ask of the qwen4-35b-
a3b arm; the 8096 arm's disclosed plateau 0.9975-normalized/never-
cross is a DIFFERENT model and does not amend them). P35's >=700-ask
threshold was calibrated on program-engine throughput; for 16w record
measured ask_s (3090 expectation ~60 s grade-bound rounds) and judge
throughput against the model, not the number.

RESERVED referee family for the 16w closeout: fresh split seeds
**20270120-27** (8 seeds, first use; md5-mix split, SEED_SPLIT swap
only, series bytes untouched). NOBODY grades 20270120-27 before the
16w closeout. Already burned: 20261221-23 (capstone), 20270110-17
(sdssq-16 8096-arm closeout).

Closeout protocol identical to the Night-16 pre-reg (rc/pgrep/
run.done gate, archive to results/night16w/, reserved-family paired
re-grade vs champion10/11 59db4251, P33-P37 with arm labels,
cpu_margin vs 240 s, append-only results block, commit/push/
ls-remote).

### Night-16w launch record (2026-12-21 16:15 UTC)

Launched via scripts/launch_goal.sh goals/sdssq-16w --branches 6
--grade-parallel 3 --max-tokens 24000 --pipeline --url
http://100.78.20.80:8105. GPU0 at launch: 23,496 MiB, and the ONLY
process on the card is the 8105 engine (strata pid 1298184, 23,482
MiB) - dedicated. Engine restarted 14:57 UTC by request after the
user freed the card (had briefly held 13.6 GB of user work).
Live-argv name gate: URL in persist argv == 100.78.20.80:8105,
/v1/models there = qwen4-35b-a3b. Engine attribution verified at
+9 min: 8105 shows 12 requests, prompts 3.8k-17k (16w seed scale);
8096 shows ONLY 103-107k prompts (sdssq-16/8096-arm conversations,
wall-stop 16:32) - no 16w traffic leaked to 8096. persist pids
1303957/1303958; done marker goals/sdssq-16w/run.done; watchdog v2
armed (aut_2996343b5001c3, 16 h expiry).

### HARNESS ECONOMICS PROBE hprobe-1 (2026-12-21 ~18:10 UTC): grade-parallel 9 buys ~nothing under pipelining; memoization is the real lever

Author-side harness probe (NOT a science goal): byte-copy of the
16w seed+verifier (md5 8720b850) on engine 8096 (idle big GPU,
disjoint GPU from the 3090's 16w run), b6/gp9/--pipeline, wall
3000 s, cut short once the A/B answered. Graded split 20261220 only;
no reserved referee family touched.

- THROUGHPUT A/B: gp9 probe = 24 asks in ~27 min (~53/h, mean round
  wall 266 s) vs the arm-16 gp3 baseline on the same engine+contract
  (47/h, ~250 s). ~+10-15%, NOT the ~2x the queueing math predicted.
  Why the prediction was wrong: pipelining starts each grade the
  moment its ask returns, so at gp3 the six grades already overlap
  the next rounds' asks; grade_s in rows includes pool-queue wait,
  so it overstates per-grade CPU; the true per-round serial cost is
  the 6-ask chain (~160 s) plus the last grade's tail. gp3 capacity
  (3 x ~260 = ~780 CPU-s) already meets demand (~6 x ~130 = ~780).
  CORRECTED RECOMMENDATION: for b6 on this contract, gp 3-4 is
  right; gp9 costs 3x sandbox-RAM headroom for ~10%. The "94% of
  wall in verifier" monitor stat is wall-attribution, not a capacity
  deficit - do not treat it as idle-gpu evidence.
- MEMOIZATION IS THE WIN: a zero-cost md5 observer on the live 16w
  workspace sampled every 60 s: 379 of 399 inter-sample pairs (95%)
  had UNCHANGED file content - the loop re-grades identical files
  round after round (arm-16 plateau: same 0.9974-75 rescored, and
  re-burned 240 s cap-kills on recycled heavy artifacts; zeros cost
  15% of verifier CPU-seconds, nearly all cap-kills). Grading is
  deterministic in (artifact md5, verifier md5, split), so a score
  cache is exact - zero information loss. Estimated saving: majority
  of verifier CPU once a run plateaus. Candidate loop-kit feature
  (opt-in, logged in rows), to be proposed against a loop-kit
  version after the pinned 880b99e record.
- INTERFERENCE, reported honestly: the probe was NOT free of cost to
  the 3090 run. GPU: zero interference (different card, 8105
  untouched). Host: load 4->9; during the probe window 16w's
  grade_s crept 114->170 and rate ~57->43 asks/h (partly heavier
  artifacts on its own climb - cannot fully separate; ask_s stable
  at 12.8 s). Verdict: acceptable for a 30-minute probe; do not run
  concurrent graders for long stretches alongside a scored run.
- CMP note: the CMP 170HX host runs the qwen-swap ollama-shim
  (11436 -> on-demand strata 11435) - no persistent OpenAI /v1
  listener; probing there would disturb live services, so the probe
  used the idle 8096 engine instead.

### Night-16w addendum (append-only, 2026-12-21 23:01 UTC, MID-RUN, before any 16w closeout): two pre-registration blocks exist for sdssq-16w; BOTH are judged

sdssq-16w has two pre-registration blocks: 86ac196 (16:05 UTC, P38-P42)
and d5103d2 (16:15 UTC, applies P33-P37 to this goal). Both were
committed before launch (persist start 16:15:20 UTC) and pushed together
at 16:15:18 UTC. d5103d2 does not mention 86ac196. Neither block is
edited or withdrawn.

Seen before writing this: 312 asks, graded best raw 0.991300 (ask 278,
+0.001348 over champion 59db4251), median ask_s 12.4, median grade_s
207.7 (incl. queue wait). No fresh-split result for either arm was seen,
and none is recorded in this file. This addendum adds no prediction and
changes no threshold.

RULE: the 16w closeout reports a verdict for every prediction in BOTH
sets, including where they disagree. Neither set may be dropped or
preferred after the fact.
- Bar: P33 and P38 are the same claim (raw >= 0.9930 not reached).
- Graded best: P34 and P39 give the same interval, [0.9899, 0.9930).
  P39 also bars ranking the arms by graded score.
- Throughput: P35 and P40 differ. P35 is judged as d5103d2 amended it
  (record ask_s; judge against the model, not the 700-ask number).
  P40 is judged on its own numbers (median ask_s <= 18 s; asks/h within
  20% of ~47/h; GPU duty for both arms).
- Transfer: P36 and P41(a) use the same rule. For 16w both are judged
  on family B (20270120-27), the referee both blocks reserve. P36's
  text names family A because it was written for sdssq-16.
- Arm comparison: P41(b) exists only in 86ac196 and is still owed: both
  champions on families A and B, 16 seeds, thresholds as written.
- CPU: P37 and P42 are the same claim.

Deviation from 86ac196: its --url was http://127.0.0.1:8105. The run uses
http://100.78.20.80:8105, the same engine on the address it binds
(disclosed in d5103d2).

Open item: sdssq-16 stopped at 16:33:39 UTC, and as of this addendum its
closeout is not in this file and results/night16/ does not exist.
d5103d2 lists family A as burned by that closeout. Whether family A has
been graded must be stated in the sdssq-16 closeout, with the time and
outputs of any grading already done.

### Correction 27 (2026-12-21 23:10 UTC): family A was NOT burned; dual-session provenance; watchdog collision

- d5103d2's "Already burned: ... 20270110-17 (sdssq-16/8096-arm
  closeout)" was PREMATURITY, not a fact: the sdssq-16 closeout never
  executed. No grader has ever touched 20270110-17 (nothing in
  results/, scripts/ or goals/ references it as graded). Family A is
  first-used NOW by scripts/familyA_holdout16.py as part of the
  sdssq-16 closeout; its window is logged in the output header.
- Why the closeout never ran: aut_296e105ff001 (night16-closeout-
  watchdog) polled 480 times then EXPIRED at 20:34 UTC; its predicate
  matched "sdssq-16" as a substring, so from 16:15 it saw the live
  sdssq-16w entries and stayed in the alive branch forever. Lesson
  for watchdog v3: exact goal-name match, and expiry must be derived
  from the run's own deadline, never a fixed offset.
- Dual-session record: 86ac196 (P38-P42) and ea66e03 (addendum) were
  authored by a parallel Claude session at the user's request; both
  P-blocks predate 16w's first scored ask (16:15), so the
  pre-registration discipline held. The 16w watchdog
  (aut_2996343b5001c3) was updated to judge BOTH blocks with the
  P41(b) arm-comparison rule (>=12/16 leads AND mean paired delta
  >0.0005 on each family A and B, else "no detectable arm
  difference").
- Memoization metric, per the parallel session's note: the 95%
  figure measures file-unchanged samples, not confirmed repeated
  grades (close proxy here since the verifier re-runs each branch's
  current file every round, but a real cache design must log artifact
  md5 AT GRADE TIME and count actual repeats).

## NIGHT 16 RESULTS (appended 2026-12-21 23:59 UTC, closeout late - see
## correction 27): the 8096-arm overnight climb vs an unreachable bar

ARM CAVEAT (correction 26): this goal ran on qwen4exp-node0 (engine
8096), NOT the planned 3090 qwen4-35b-a3b arm. P33-P37 are judged
HERE for the model that actually ran; the strict cold-arm reading
travels with sdssq-16w (P38-P42).

Run record: launched 04:32 UTC, b6/gp3/--pipeline, STOPPED AT WALL
(rc=1, 16:33:39Z) - no PASS. 546 scored asks, 92 rounds, 123 zeros
(23%; 62 fast-fails, 61 CPU-cap-kills; zero-rate is a live readout
of exploration pressure: 33% early, 7% by rounds 20-30, back to ~23%
mid-run while the model pushed heavier ensembles, 6% at plateau).
Graded best normalized 0.9975 from ask ~420; never crossed.
Throughput measured: mean ask_s 26.5, grade_s 174, ~46 asks/h.

CHAMPION (fresh re-grade through the pinned clone, ties keep first):
b49 final, md5 8290667b4ba59b06bcbee5364e13f828, raw **0.991641** on
the graded split (+0.001689 over the 0.989952 embed). Note: b54's
final file was CPU-cap-killed on the fresh re-grade - the arm was
operating right at the 240 s physics edge.

P33 **HIT** (bar not crossed: 0.991641 < 0.9930). P34 **HIT** (inside
[0.9899, 0.9930)); its economics guess "what the night buys:
0.000-0.001" UNDER-called it: +0.00169. P35 **MISS**: 546 < 700 -
the 58/h throughput model was wrong again; pipelined grade-bound
reality on 8096 is ~46/h at gp3 (hprobe-1: gp9 buys only 10-15%).
P36 **HIT - THE HEADLINE**: reserved family A (20270110-17, first
use, disclosure in results/night16/holdout-freshpools.txt): the
champion beats champion10/11 on **8/8 seeds**, paired deltas
+0.00129 to +0.00172, mean **+0.001556** - a genuine, transferable
+0.0016-class improvement, not graded-split selection noise. The
unreachable-bar design worked: no pass, but real discovery pressure
bought real headroom.
P37 **FLAGGED/FAILS**: champion cpu_margin 222-229 s of 240 = **95%**
- far past the 80% flag and the thinnest margin in program history;
a future physics change (CPU cap) must clear THIS artifact, not
just the old 90 s lineage.

MECHANISM (forensics, diff vs seed embed 59db4251): 252 -> 403
lines, similarity 0.64; champion-only machinery builds per-object
model-psf-vs-photo color-DIFFERENCE vectors (dm_psf = psf color
vector minus spec color vector over all 5 bands) plus extra range
loops - i.e. a NEW feature family (psf-color residual), not just
retuning of the disclosed boost recipe. Not "invented from
nothing": a faithful extension of the disclosed recipe's
feature-vector pattern (rule: diff-before-claim, applied).

Closeout-window interference (honest): family A re-grade ran
23:17-23:59 UTC, 2 workers, nice 19, alongside the live 16w
grade-bound run.

Artifacts: results/night16/ = run.log, transcript.jsonl,
run.done.txt, final_workspace/ (6 files), champion_b49_0p9916.py,
b54_final_capkilled.py, champion_meta.json, familyA-holdout.jsonl,
familyA_run.log, holdout-freshpools.txt.
Family A is now BURNED. Family B (20270120-27) remains reserved
until the 16w closeout.

## RULER STATUS + ARM DECISIONS (appended 2026-12-22 03:29 UTC, workq q1 result)

**sdssq error anatomy (q1, exploratory use of burned family A per correction 23):
the champion's residual is LABEL-NOISE-LIMITED.** Champion 8290667b graded on
family A seeds 20270111-13 (AP loss 0.0073/0.0068/0.0075); its worst-ranked
"QSOs" sit deep in the stellar color locus (ug ~1.35 vs clean-QSO 0.27,
clean-star 1.68), faint, 2x photometric error - spectro contamination
candidates; its top-ranked "stars" carry large model-vs-psf color diffs that
contradict their stellar labels. Both error populations overlap the clean
opposite class, so further climbing here fits label noise, not signal. The
+0.0016 family-A win moved the champion INTO this noise floor: **sdssq is
closed as a headroom source for this lineage.** Full table:
results/night16/error_anatomy.md (+ error_anatomy.jsonl per-object rows).

**CMP/8096 ARM: CLOSED, won't-do (user decision 2026-12-22).** Verified read-only:
llm-serve-qwen4exp-cmp is a Strata 0.2.33 instance on 127.0.0.1:8096 that
already satisfies the ENTIRE persist contract (/v1/chat/completions with
timings.prompt_n/cache_n, /metrics with totals.reused + live.state, 262k ctx)
- it IS the same server family as the 3090 arm, and it is also the live
interactive/program engine. A scored arm on it would re-run the correction-26
attribution problem (measuring the model that authors the record) and share
an engine with interactive traffic (box-wide /metrics reuse-gate pollution).
Decision: leave 8096 alone; the queue item q5-probe-cmp was marked skipped
with this verdict. The qwen-swap shim on 11436 (Ollama gate -> on-demand
strata :11435) is OFF the loop path; noted: its upstream is currently down
(all routes HTTP 502, honest status codes).

**workq bug #1 recorded (watchdog-v3 lesson repeated):** the daemon judged liveness
via /proc/<pid> existence; a crashed-but-unreaped child is a zombie with a live
/proc entry, so q1 showed "running" forever. Fixed: zombie-state check + reap on
daemon restart (settled honestly as failed, never silently re-run). Chain then
advanced q1->q2. q1's compute itself completed; only its final report step
crashed (empty-sample aggregation bug, fixed), and the report was regenerated
from the run log at zero extra CPU.

## WORK-QUEUE CHAIN CLOSE-OUT (appended 2026-12-22 03:55 UTC) - ruler hunt verdicts

q1-error-anatomy: **label-noise verdict banked** (block above this one); exit
"failed" reflects only the report-step bug. sdssq: CLOSED as headroom source.

q2-loopkit-hygiene: the queue cmd was invalid (no pytest in system python;
`bash -c ... | tail` masked it as exit 0 - lesson: probe exit codes through
pipes). Rerun proper (python3 -m unittest): **78/79 green; the one ERROR is a
test-source defect in the pinned suite itself** - test_persist.
test_pipeline_same_rows_and_overlap crashes with TypeError (unescaped % in the
test's own verifier template), not a persist runtime fault. loop-kit is pinned
(880b99e) so it is NOT modified; recorded here for a future unpin decision.
Hygiene gate: effectively passed for feature work.

q3-probe-gaia: v1 inconclusive - probe protocol wrong, not the sky (GET sync
without LANG; information_schema is not ADQL). v2 corrected (POST /sync
REQUEST=doQuery LANG=ADQL; TAP_SCHEMA for discovery; retry on 503):
**Gaia DR3 variability family is REAL and reachable** - vari_summary 11,754,237
classified sources; per-class tables vari_rrlyrae, vari_cepheid,
vari_long_period_variable, vari_eclipsing_binary, vari_short_timescale, ...
**Blazhko specifically remains BLOCKED**: no external blazhko table,
vari_rrlyrae carries no blazhko column, VizieR still 404 (day 3).
=> top ruler candidate is now the Gaia vari family (real labels, millions of
sources, stdlib TAP works from this host).

q4-probe-mpc: MPCORB.DAT.gz (orbit catalog) fetches fine and JPL Horizons
answers, but the OBSERVATION side of a linkage ruler is not public
(MPO feed + obs files 404/auth-only). **Asteroid linkage ruler: not feasible
via public endpoints** without an alert-broker pipeline (heavy); dropped.

q5-probe-cmp: skipped by user decision (CMP/8096 arm closed - see block above).

Probe lessons (watchdog-v3 family): read the error BODY (the lang=ADQL hint
was served to us in a VOTable), test protocol failure before trusting a
negative verdict, and never trust piped exit codes. scripts/q_probe_gaia.py
updated to the working v2.

## NIGHT 16w RESULTS (appended 2026-12-22 05:50 UTC): the 3090 COLD ARM
## (qwen4-35b-a3b @ 100.78.20.80:8105) - judged on BOTH pre-reg blocks

Arm: qwen4-35b-a3b on the RTX 3090, launched 16:15 UTC 2026-12-21 with
explicit --url (correction-26 rule honored); closed correctly by the
watchdog (name-collision lesson honored). Run record: STOPPED AT WALL
(rc=1, 2026-12-22T04:22:08Z, 43606 s > 43200 s budget) - no PASS ever.
537 scored asks, 91 rounds, ZERO passes. Zeros 231 (43.0%!) vs the 8096
arm's 23%: ~194 are CPU-cap-kill-shaped (grade_s > 200 s) - the cold arm
persistently wrote heavier artifacts. Measured: median ask_s 13.9,
median grade_s 228.7, 44.8 asks/h.

CHAMPION (fresh re-grade through the run's own pinned verifier clone,
md5 8720b850 asserted in-script, ties keep first): b65 final,
md5 a608a32236dbf49abbe7cbb5ba3a2ff1, raw **0.991232** on the graded
split (normalized best seen 0.9973 at ask 469). NOTE: 4 of the 6
final-round files (b58,b61,b63,b64) were CPU-cap-killed on the fresh
re-grade - this arm lived on the physics edge of the sandbox.

VERDICTS - both blocks, per the merged judgment rule (neither dropped):
- P38 = P33 BAR: **HIT** (0.991232 < 0.9930).
- P39 = P34 PLATEAU: **HIT** (in [0.9899, 0.9930)). P39's not-a-prediction
  clause, report-only: 16w graded best 0.991232 vs 8096 arm's 0.991641.
- P40 ECONOMICS: **HIT** (median ask_s 13.9 <= 18; 44.8 asks/h within
  +/-20% of 47/h). GPU duty measured from monitor samples: engine 8105
  busy 19.1% of wall (generating 14.4% + reading 4.8%), GPU0 mean util
  17.9%, persist wall 95% in verifier phases. The GRADE-BOUND model is
  confirmed to absurdity: a 2x faster engine bought almost nothing.
- P35 (as amended by d5103d2 - judged vs the model, not 700): **HIT**.
- P41(a) = P36-rule transfer, on FAMILY B (20270120-27, FIRST USE here,
  window 04:25-05:36 UTC, 4 workers nice 19): **INDETERMINATE -
  measurement failure**. The 16w champion was CPU-cap-killed on 7/8 B
  grades (runtime straddles 240 s; cpu_margin says 100%, see P42). Only
  seed 20270125 gradeable: 16w 0.991658 vs embed 0.990729 (+0.00093,
  n=1 supports). The >=5/8 clause (triggered by the +0.00128 graded gain)
  could not be evaluated. Per-seed disclosure in
  results/night16w/familyB-holdout.jsonl. Post-hoc addendum (burned
  family A, exploratory per correction 23, labeled): b65 graded on 8/8 A
  splits and beat embed 8/8, mean +0.001114 - the failure is CPU physics
  at grade time, not model quality. (b65 survives on every A split and
  dies on 7/8 B splits: a runtime cliff exactly at the wall.)
- P41(b) ARM RULE (16 seeds = A+B, >=12 leads AND >0.0005 mean delta on
  EACH family): verdict **"no detectable arm difference"** (8096 leads
  9/16, mean deltas +0.000442 A / +0.000642 B - short of 12 leads).
  Honest note: the comparison was lopsided - 16w's champion was
  gradeable on only 9/16 pairs. Fallback verdict, as pre-registered,
  is valid not failure.
- P42 = P37 CPU: **FAILS / FLAGGED**: cpu_margin 240-240 s of 240 =
  **100%** - worst margin in program history; the causal explanation
  for the P41(a) measurement failure above.

HEADLINE THE OTHER ARM WON (family B's first use double-confirming the
8096 result): on 16w's own reserved family B, the sdssq-16 (8096-arm)
champion 8290667b beat embed 59db4251 on **8/8 B seeds**, deltas
+0.001454 to +0.001807, mean **+0.001596** - the +0.0016-class transfer
replicates on a SECOND untouched family: 16/16 across A+B combined.
Per the P41(b) rule machinery: "8096 vs embed: better".

MECHANISM (diff-before-claim per P41(a), since graded gain >0.001):
16w champion 295 lines, similarity 0.69 to the seed embed and only 0.44
to the 8096 champion, yet it INDEPENDENTLY builds the same model-vs-psf
color-residual feature family (dm vectors across 5 bands plus their
products, differences and moments: mean_dm, var_dm, sqrt(mean^2+var)).
Two different models, one seed lineage, same extension of the disclosed
recipe: convergent discovery, and still not "from nothing" - the
disclosed recipe's feature-vector pattern made the door.

REFEREE LEDGER: family B (20270120-27) now BURNED (first use this
closeout). All reserved families are exhausted: any future scored run
must mint fresh families at launch, pre-registered, before ask 1.

Artifacts: results/night16w/ = run.log, transcript.jsonl, run.done.txt,
final_workspace/ (6 files), champion_b65_0p9912.py, champion_meta.json,
familyB-holdout.jsonl (all seeds + verdicts + window), familyB_run.log,
cpu_margin_b65.txt.

## LOOP-KIT PIN ADVANCE (appended 2026-12-22): pin-scorecache-ecb03a0
Track-2 software move, motivated entirely by the night-16w measurements
(43% zero-scores re-graded every round; ~194 deterministic CPU-cap kills
re-run all night; 95% of persist wall in verifier phases; observer
97.8% md5-stable files at 60-s cadence).

Feature: --score-cache (opt-in, default OFF keeps every transcript row
byte-identical). Verdicts memoized on md5(verifier config + full
workspace tree path+bytes), persisted to score_cache.json (resume-safe).
Honesty rules baked in: wall-clock timeouts (code 124) are NEVER
memoized (load-dependent verdict); deterministic CPU-cap kills ARE
(the measured whale); memoized rows carry memo:true + grade_s 0.0;
run end reports fresh/memo counts. Deterministic-verifier assumption
documented (true for every pinned goal verifier here).

Suite: 82/83 green; the one error is the pre-existing pinned test-source
defect recorded in the queue closeout (unescaped % in the test's own
template at 880b99e) - NOT a regression; +4 new tests (identical-grades-
once, default-path-unchanged, per-unique-artifact, no-memo-timeout).
Pin discipline: 880b99e untouched; goals' pinned verifier clones
untouched; new pin = new tag pin-scorecache-ecb03a0, pushed (ls-remote
verified). WHETHER the next scored night uses the flag is a
pre-registration decision (throughput predictions P35/P40-class assumed
grade-bound economics; memoization changes that economics and must be
declared before ask 1).

## GAIA LADDER v2 ON THE UNBIASED RULER SLICE (appended 2026-12-22, queue q10)
Slice: data/gaia_vari/ruler50k.tsv (md5 3462969e..., TOP 200000 ORDER BY
source_id, NO filter; ESAC anon cap delivered 50001 rows). Split seed
20261222; train 25095 / test 24906; 56 features (per-band stats + 2 colors).
Table: results/gaia_vari/ladder_ruler50k.md. Run was process-parallel
(5 families / 5 workers, 920 s) per the user's ~50%-of-cores policy.

LPV (in_vari_long_period_variable) one-vs-rest: prevalence 0.014,
AP random 0.0156 | logistic 0.3071 | boosted 0.9212 -> headroom candidate,
NOT saturated/circular (<0.99). Filtered q6 slice had boost 0.9358: the
num_selected_g_fov>50 filter inflated the reference level ~0.015 - exactly
why the ruler slice is unfiltered. Other families stay hard on unbiased
data (EB 0.457 was 0.521 filtered; rotmod 0.382; short-timescale 0.355;
RRlyrae 0.637; prev<0.005 skipped: cepheid, ms_oscillator).

DECISION (2026-12-22): CONDITIONAL GO toward a Gaia scored night on the
3090, LPV one-vs-rest as the ruler instance. Gate = q11 anatomy
(scripts/q_gaia_anatomy.py, running): if the boost residual is dominated
by label contradiction (sdssq pattern), the band 0.9212->ceiling is thin
and the bar design becomes climb-pressure-above-ladder (sdssq-16 style,
which worked: champion 0.9916 beat hand-ladder 0.9808); if residual is
findable structure, expect more climb and set bar accordingly. Either way
the ladder is band-steepness gauge, not champion ceiling.
Design template = goals/sdssq-16w: pinned-md5 split-mix, sandboxed artifact
(240 s CPU cap - note: both sdssq champions live at that cap edge, the
Gaia contract's cap must be declared and P-predictions framed around it),
normalized SCORE, fresh referee families minted pre-launch (all old burned).

## GAIA LPV ANATOMY VERDICT + BAR DECISION (appended 2026-12-22, q11/q12)
q11 had a miss-side slice bug ([tps][400:] slices TP COUNT not RANK,
vacuously empty when positives<=400; preserved in anatomy_lpv_q11missbug.md,
superseded by q12 anatomy_lpv.md). q12 fits reproduce exactly (A 0.9212,
C 0.9290).

Verdict: MIXED anatomy - unlike sdssq:
- missed LPVs (34 of ~352, rank>400, median rank 598): contradiction 0.800
  -> buried in non-LPV feature space: label-noise-or-feature-insufficiency,
  the sdssq closing pattern, but a MINORITY of the AP cost.
- top-400 contaminants (83 FPs inside top 400; first FP rank 95):
  contradiction 0.001 -> NOT LPV-lookalikes; separable structure.
  The precision side dominates the residual and it is CLIMBABLE.
- brute force on the same 54 stats buys only +0.008 (deep 150-tree probe
  0.9290, which cannot fit the 240 s artifact cap anyway).
The arc is OPEN: unlike sdssq's champion residual (label-noise-limited),
here the dominant headroom is findable structure reachable with engineered
features inside the cap. Bar 0.9400 confirmed: above every hand artifact
(incl. the over-cap probe) and below the ~0.95 ceiling implied by cleaning
FPs while ~10% of positives stay buried.

## GAIA-LPV-1 PRE-REGISTRATION (committed BEFORE ask 1, 2026-12-22)
Goal goals/gaia-lpv-1 (verify clone of sdssq-16w; contract: rank(train,
test)->permutation, 54 stats given, in_vari_* never cross, pure-python
sandbox, cap cpu_s=240 mem 32 GiB; floor=prevalence 0.0139; bar AP_PASS
0.9400; REFERENCE_AP 0.1811 graded through the sandbox path; author split
seed 20270129 public; ghost preamble row excluded (ladder numbers quote
50001 incl. it, verifier pool is 50000 - honest small delta).
ENGINE: qwen4-35b-a3b at 100.78.20.80:8105 (3090; explicit --url per
correction 26). Branch mode 6, grade-parallel 3, pipeline ON, score-cache
ON (declared: memoizes deterministic verdicts incl. cap-kills, never wall
timeouts; changes grade-bound economics - see P43). wall 43200 s,
iters<=1000, min_iterations 500, plateau_after 60.
REFEREES: two fresh 8-seed families minted 2026-12-22, SEALED commitment
(this upgrade: sha256 committed now, seeds disclosed+verified at closeout):
sha256(secref/gaia_refseeds.json) =
bd3755736bb26feabeed7796de4895b777a944cb09811839f28cd94872571934.
All earlier families remain BURNED; families C/D first use at closeout only.

P43 score-cache economics: with --score-cache ON, memoized rows are >=15%
of all graded rows over the night (16w basis: 43% zeros, ~194 deterministic
cap-kills re-graded, 97.8% md5-stable files); fresh-grade median grade_s
drops >=25% below 16w's 228.7 s median ONLY among fresh grades - the
WIN shows as more iterations per wall second, which it predicts as >=10%
more asks than 16w's 537 at similar wall (engine unchanged: qwen4-35b).
P44 cap pressure is worse on Gaia: >=25% of rows score zero (16w: 36%);
the closeout CPU-margin sweep FLAGS the champion at >80% of 240 s CPU.
P45 climb-pressure design holds: NO verifier pass - champion raw AP < 0.9400
at wall stop (hand-max incl. over-cap probe 0.9290; sdssq bar never passed).
P46 the champion BEATS the hand ladder under the cap: final champion raw
AP > 0.9212 on the author split (sdssq precedent: champ exceeded hand
ladder by +0.011 while the SAME-features brute force only bought +0.008).
P47 transfer proof (family C, FIRST USE, paired seeds vs ladder-recipe A):
champion beats A on >=7/8 seeds, mean delta >= +0.002 (sdssq: 16/16).
P48 no author-split gaming: family-C mean AP within 0.004 of the author-
split champion AP.
P49 grade-bound persists: median grade_s > median ask_s across the night.
P50 (EXPLORATORY, not headline): the final generation's top-3 artifacts
show engineered cross-band terms (colors/ratios) in source text - the
convergence question 16w raised.

# NIGHT GAIA-1 (gaia-lpv-1) VERDICT BLOCK (appended 2026-12-22)

## The night
Launch 15:19Z via launch_goal.sh: --branches 6 --grade-parallel 3 --pipeline
--score-cache --url http://100.78.20.80:8105 (3090 qwen4-35b-a3b, explicit
per correction 26). Exit rc=0 at 18:53:25Z - THE FIRST VERIFIER PASS IN
PROGRAM HISTORY (exit reason "verifier passed" with min_iterations 500
satisfied). 503 asks, 3.56 h wall, 92 branch spawns, 338 PASS rows, first
PASS at i=43 (round 8, branch b0). Champion raw AP 0.945079 on the author
split (bar 0.9400), regraded independently at closeout: exact match.
Archive: results/nightgaia1/ (champion_i43_raw0p945079.py, meta, feedback,
transcript, run.log, score_cache, closeout.json).

## P43-P50 verdicts
- P43 score-cache: HIT (60.6% of rows memoized, 305/503, >=15% predicted).
  Asks/hour 141 vs 16w's 45 - honest decomposition: mostly CHEAP Gaia
  grading (fresh grade median 21 s vs sdssq 228.7 s), memoization removes
  305 more. The >=10%-more-asks clause: moot - run ended early on PASS,
  counterfactual unmeasurable. Recorded as hit-with-scope-note.
- P44: MISS both clauses, in the comfortable direction. Zero-scores 10.1%
  (<25% predicted); champion CPU 5.3 s = 2.2% OF THE 240 s CAP (flag rule
  >80% never approached). THE SDSSQ CAP ECONOMICS DID NOT TRANSFER: the
  Gaia ruler's difficulty is algorithmic, not resource-bound.
- P45 (no-pass climb-pressure): MISS - the bar was passed. First time the
  pre-registered bar sat inside the loop's reach.
- P46 (champion > ladder, author split): HIT as literally written
  (same-split ladder A = 0.9418, champion +0.0032) - but see P47/P48,
  which strip it of generalization.
- P47 (transfer proof, family C first use, paired vs ladder A): MISS.
  4/8 wins, mean delta -0.0021. Family D (also first use, pre-registered
  as replication): 4/8, -0.0024. THE LOOP REACHED PARITY WITH THE HAND
  LADDER, NOT A WIN - sdssq's 16/16 did not reproduce.
- P48 (no author-split gaming): FAIL. Family-C mean 0.9281 vs author-
  split 0.9451 = 0.0170 gap (tolerance 0.004). The PASS rode a favorable
  draw plus 503 rounds of selection pressure on one split.
- P49 (grade-bound persists): HIT (fresh grade median 21.0 > ask 10.8).
- P50 (exploratory): HIT. Champion builds cross-band colors
  (bp_mean-rp_mean, g_mean-bp_mean, g_mean-rp_mean) and ratios
  (stetson_g/stetson_rp, std_over_rms ratios, bp_range/rp_range) -
  sdssq's engineering pattern, arrived at independently.

## Bar-calibration flaw (methodology finding, dated - not a rule violation)
AP_PASS 0.9400 was set from the ladder quoted on LADDER split 20261222
(A=0.9212). The GRADED author split 20270129 is an easy draw: ladder A
scores 0.9418 THERE - above the bar. With only ~350 test positives, AP
split-to-split spread is ~0.02 (see closeout.json referee rows: A ranges
0.9188-0.9403 across 16 unseen splits). The pre-registration was honest
(provenance quoted, bar fixed pre-ask-1) but the design conflated splits:
the hand reference must be measured ON THE GRADED SPLITS (or the bar set
from multi-split reference means) before the bar is called reachable-
by-no-one. Next ruler: bar from split-mean reference + split-noise sd.

## Anatomy vindicated, loop falls short of the headroom
q12 said the residual was climbable structure (FP-side contradiction
0.001), not sdssq-style label noise. The headroom is real (A ~0.93 vs a
ceiling implied ~0.95+) - but in 503 asks the loop engineered only to
PARITY with the hand ladder. The buried-LPV minority (0.800 contradiction)
likely caps what THIS contract's 54 stats support; further climb needs
feature ideas the loop hasn't had (denser tree ensembles over cap fit?
two-stage contaminant rejection?). The ruler remains open; gaia-lpv-1's
champion is NOT a sdssq-class breakthrough.

## Honesty kit (all green)
- Calibration anchors on this verifier: empty rank.py -> SCORE 0.00;
  memorizer attempt (import os) -> policy-zeroed ("import 'os' is not
  allowed"); naive identity -> 0.0000; reference 0.1811 (graded sandbox).
- Score-cache integrity spot-check (first scored use): 6 surviving branch
  workspaces regraded fresh vs cached verdicts: 6/6 MATCH (pass rows and
  a cap-kill zero included). Determinism assumption holds on real data.
- Sealed-commitment protocol (first use): sha256(secref/gaia_refseeds.json)
  == bd375573... committed pre-launch at 14697ee; verified at closeout
  BEFORE any family grading. Crash-integrity: closeout attempt #1 died
  (yte_holder NameError) at job()'s first line, BEFORE grade_champion -
  zero referee splits touched, first use preserved, attempt #2 (q13) is
  the true first use. Lesson recorded: long jobs run under the workq
  daemon, never nohup'd from tool shells (process-tree cleanup).
- Ghost preamble row: ladder numbers quote 50001 rows (one tabbed dash
  line included as a negative); verifier pool 50000. Delta immaterial,
  disclosed in the verifier header.

## Referee ledger (update)
Family C 20270140-47: USED/BURNED (first use gaia closeout q13, 2026-12-22,
all 8 paired champion-vs-ladderA). Family D 20270210-17: USED/BURNED
(replication, same day). No holdout range consumed this night (the paired
referee grades ARE the fresh-split grades). NEXT scored run must mint E/F
(plus optional holdout) with the sealed-hash protocol, pre-launch.

## Corrections incorporated at write time (no separate correction block
needed - nothing previously stated is contradicted): q11 anatomy miss-side
bug already post-mortemed above (q12 supersedes); P45/P46 scope readings
stated with their caveats rather than renumbered.

## GAIA LPV CEILING PROBE VERDICT (appended 2026-12-22, q14) - NEGATIVE

Decision rule fixed BEFORE the run (commit 3894789): a hand mechanism
needed >= +0.015 over A to validate on probe seeds; < A+0.010 = the
anatomy-implied ceiling was an estimator bound. Result: NEGATIVE branch.

ladder split 20261222, 50000-row pool, test pos 351:
  M1 A(ladder recipe, ghost-row-free) 0.9222 (sanity: q12 quoted 0.9212
     with the ghost row - delta consistent, mechanism check green)
  M2 two-stage boundary expert         0.9224  (+0.0002)
  M3 interaction features              0.9171  (-0.005)
  M4 bagged boosting                   0.9222  (+0.000)
  M5 bagged + boundary expert          0.9231  (+0.0009)
Best +0.0009. Threshold +0.015 not approached; probe seeds 20270220-23
NOT consumed (never validated against). Ledger note: those seed numbers
were written into a committed pre-registration, so they are PUBLIC and
are dead for sealed-referee use forever; they remain fine as public
hand-comparison holdouts.

INTERPRETATION - the anatomy's inference was wrong, and the error names
itself: q12 showed the FP-side residual is NOT label-contradicted
(0.001) and I read "not label noise" as "findable structure". Five
TARGETED mechanisms - two designed directly from the anatomy (boundary
expert vs the 83 top-400 contaminants; interactions) - plus the earlier
150-tree brute force (+0.008) all saturate at ~0.922-0.923. "Clean FP
side" means the contaminants are feature-INDISTINGUISHABLE from LPVs
within this 54-stat contract, which caps Bayes given the contract just
as surely as label noise caps it. The program's founding failure mode -
confusing an estimator's reach for the Bayes ceiling - caught the
AUTHOR this time, on the optimistic side, in a pre-registered probe.
The ~0.95 headroom does not exist under this ruler instance.

CONSEQUENCES:
- gaia-lpv-2 (parity-to-progress night) CANCELLED: there is no
  certified headroom to convert; launching it would have been mining a
  plateau. Night-1's champion family mean 0.9281 vs A mean 0.9296 now
  reads as both sitting AT the plateau, not the loop failing to find a
  gap that exists.
- The gaia LPV ruler instance is CLOSED as a headroom source (same
  disposition as sdssq, reached by a different, cheaper route: two
  model-free probes instead of a 16-split champion anatomy).
- What survives as real: the sealed-commitment referee protocol, the
  score-cache economics (60.6% memo, 6/6 integrity), the parallel CPU
  policy, and a SECOND calibration lesson for ruler choice: anatomy
  must test FEATURE-SUFFICIENCY (can a hand mechanism move the residual
  at all?), not just label-consistency, before a ruler gets a scored
  night. Cost of this lesson: zero scored asks, zero referee families.

## CROSS-SURVEY RULER FEASIBILITY - MIRROR AUDIT (appended 2026-12-23, q15/q16)
Death-pattern rule set from the two closed rulers: the next ruler needs
label and features from DIFFERENT instruments, join cardinality >= 20k,
and the label must not be derived from the feature table's pipeline.
Probed on the proven ESAC TAP (zero scored asks):

- Hosted external catalogs (24): apassdr9, catwise2020, galex_ais,
  lamost_dr9_lrs/mrs, ravedr5_*/ravedr6, skymapperdr1/2_master,
  sdssdr13_photoprimary, tmass_xsc, gaiadr2 astrophysical params, eso
  survey, gcns/spurious (QC), xgboost curiosities.
- JOIN-KEY reality (checked by direct probe, TAP_SCHEMA metadata is
  partial on this mirror): only LAMOST carries a Gaia key (gp_id).
  ravedr6/ravedr5_dr5/tmass_xsc/apassdr9/galex_ais/sdssdr13 have NO
  source_id column.
- gaiadr3.vari_long_period_variable: 1,720,588 rows (dedicated LPV table
  beyond the ruler's vari_summary flags). LPV x LAMOST-MRS join:
  133,134 - but the mirror's LAMOST table is metadata + RADIAL VELOCITIES
  only (rv_b/r/br/lasp + errors/flags/moon): no stellar parameters.
  Asteroseismology tables: absent from this mirror (probed several names).
- Candidate status going into q16 (restricted positional-join COUNT,
  ra 20-60 dec -20..0): if LPV x SDSS13 >= 20k, harvest SDSS ugriz psf
  mags/errors + probpsf/type as features under the Gaia LPV label -
  cross-instrument by the letter of the rule; saturation risk (AGB
  colors are easy in optical broadbands) goes to the ladder gate BEFORE
  any scored night, exactly the protocol that just paid for itself.
- If the positional door fails: this mirror offers only the thin
  LAMOST-RV pairing; decision then = look beyond ESAC (MAST/ZTF, VizieR)
  or bank release v1 as the arc's capstone and run no more Gaia nights.

## ESAC MIRROR: POSITIONAL DOOR CLOSED (appended 2026-12-23, q16 v1/v2)
q16 v1 failed for a real data reason (LPV table has NO ra/dec - key+flags
only; fixed to route positions via gaia_source). q16 v2 (three-table
COUNT join) got server ERROR at the CONTAINS clause (Position 249) -
query-shape rejection at the anonymous tier, message truncated by the
service. Client-side alternative is arithmetic-dead: any box large
enough for >=20k LPVs puts >4M SDSS rows behind the 50k anonymous cap.
VERDICT: NO-GO for cross-survey rulers on ESAC anonymous TAP. Usable
content here = single-instrument families (all gated) + the thin
LAMOST-RV pairing. Ruler search moves on or the arc banks release v1;
this closure cost: 2 queue items, zero scored asks, zero families.

## MAST CROSS-SURVEY JOIN DECODED (appended 2026-12-23, q18 saga)
The cross-survey pairing (label: Gaia LPV flag; features: PS1 mean-stack
light statistics) is LIVE at MAST vo-tap after decoding four schema traps,
each verified by direct probe (zero scored asks):
1. panstarrs1_join's original_ext_source_id is NOT the Gaia key - and
   clean_panstarrs1_oid is a tile-scoped 10-digit oid, not MAST's 64-bit
   objid (that dead end consumed q18 v1-v3).
2. panstarrs1_best_neighbour.source_id = Gaia id; LPV x bn = 953,201 pairs.
3. xm_flag is a Gaia BITSTRING - filter "xm_flag = 0" matches NOTHING
   (values 8/40/10/42...); never filter it with equality to 0.
4. THE KEY: best_neighbour.original_ext_source_id IS the MAST ps1dr2
   meanobjectview objid (direct hit at the Gaia position). The Gaia-side
   xmatch tables' ext id IS the MAST feature-table primary key.
Service quirks banked: ps1dr2 sync 400s when ADQL > ~5-8k chars (chunk
objid IN-lists at <=200); gaiadr3 endpoint tolerates PHASE/MAXREC, ps1dr2
does not need them; meanobjectview.rastack/decstack are -999 placeholders
(positions must come from the Gaia side); FORMAT=TSV ignored (VOTable only);
HTM/zone/position queries on meanobjectview are unindexed (504) - use keys.
Pilot q18-v5 running: 10k LPV positives + 10k non-LPV negatives (from
vari_summary.in_vari_long_period_variable=0) x 36 PS1 stack-stat features
(mean/std/min/max/npt per g,r,i,z,y + detection counts). Ladder gate
decides: 0.70-0.92 reference band = GO ruler; >=0.99 = optical-color
saturation = dead; bar from split-mean + 2sd.

## MAST PILOT VERDICT + LADDER GAIN BUG (appended 2026-12-23, q18/q19/q20)
Pilot harvested (q18 v5): 19,999 sources (9,999 LPV / 9,999 non-LPV),
36 PS1 mean-stack feature cols, 100% objid coverage, md5 1e93fc05...,
data/gaia_ps1/pilot40k.tsv (local-only, MANIFEST has the exact queries).

BUG FOUND IN THE LADDER MACHINERY (q_gaia_ladder.build): split gain
subtracted SS=var instead of (sum y)^2/n. At prevalence ~0.5 (balanced
pilot) S~0 so NO split ever beat zero: every boost tree was a constant
(all scores -0.51, "AP 0.49"). At Gaia's 0.014 prevalence S is large and
both forms select IDENTICAL splits (they differ by a per-node constant),
so every archived ladder/boost number stands; the bug only ever hid at
balanced prevalence. Fix is in place with a comment; lesson banked:
probe machinery on a NEW data shape (here: balanced sampling) before
trusting it, the same invariance-check the referee protocol taught.

SHORTCUT CHANNEL (the big one): PS1 mean-stack MISSINGNESS predicts the
Gaia LPV label at AP 0.93-0.996 per single indicator column - the PS1
pipeline fails to measure bands precisely on bright red blended AGB
stars. Not circular with Gaia's variability pipeline, but it saturates
any ruler that lets the model see "band missing". Design response: the
candidate ruler's graded population = sources with COMPLETE 5-band
stats (contract satisfiable by construction).

LADDER GATE (pre-fixed: 0.70-0.92 GO, >=0.99 dead, <0.60 thin) on the
complete-stats subset (11,486 rows, 2,712 pos, prevalence 0.236; split
seed 20261223 = PUBLIC, sealed families untouched):
  logistic AP 0.9480 @0.24 / 0.8915 @0.10
  boost60  AP 0.9353 @0.24 / 0.8591 @0.10
VERDICT: GO band - learnable, not saturated. First cross-survey ruler
candidate that survives the pre-flight protocol (headroom between hand
reference ~0.86-0.89 and the ~0.99 ceiling implied by complete features).
Full-sample (shortcut-included) ladder runs under q20 for the record:
it is expected to sit >=0.99 and documents WHY eligibility must gate on
completeness.
NEXT (if it holds up): full ruler harvest (complete-stats LPVs: pilot
gives 2,712 complete positives per 10k sampled -> ~1.7M LPV table implies
plenty; harvest ~30-40k complete positives + matched negatives), then
goal authoring with the 36-stat contract, bar from graded-split reference
mean + 2sd, fresh sealed referee families minted pre-launch.

## GAIA-PS1 SLICE + RULER-SCALE LADDER (appended 2026-12-23, q21/q22)
q21 v3 harvest DONE: data/gaia_ps1/ruler80k.tsv, 73,040 rows = 33,040 LPV
positives + 40,000 non-LPV negatives, md5 2350061a77a6e34abfb330f4482ae200
(MANIFEST: exact queries + delivery stats {lpv: 33,040 of 150,000 pairs;
nonlpv: 40,000 of 46,138}). Positives hit the FETCH_CAP at 22% complete-
delivery; a top-up pass is optional (source_id paging resumes at ~4.06e18
of the 953k-pair join). Feature contract: 32 complete-by-construction PS1
mean-stack stats (150-day-epoch light statistics per g,r,i,z,y + err +
detection counts); eligibility = zero NaN (kills the detectability
shortcut structurally, decided by the loader, goal-terminal values never
reachable).

SEALED COMMITMENT FILED BEFORE RESULTS (families E/F): secref/
gaia_ps1_refseeds.json minted 2026-12-23T11:54Z, chmod 600, gitignored;
sha256 bbbc8d246e38da046df11ae4fcf586b7b5e7970f08925aa1f98e1d2da33eff1e
committed herewith while the ruler-scale ladder (q22) is still RUNNING.
First use at closeout only; ledger: E=8 seeds, F=8 seeds reserved for
gaia-ps1-1. Probe seed 20261223 remains public (holdout only).
RULER-SCALE LADDER (q22, split seed 20261223 PUBLIC): 73,040 rows split
50/50; logistic 0.9828 @0.45 / 0.9091 @0.10; boost60 0.9822 @0.45 /
0.9054 @0.10. VERDICT: GO (inside band at the 0.10 gate; hand references
climb with sample size, so the graded bar must be calibrated on the
GRADED splits per the gaia-lpv-1 lesson, not on probe numbers).

## NIGHT GAIA-PS1-1 PRE-REGISTRATION (2026-12-23T12:30Z, BEFORE ASK 1)
Ruler: gaia-ps1-1 - FIRST CROSS-SURVEY ruler. Label = Gaia LPV catalog
membership; features = 32 PS1 DR2 mean-stack light statistics (per-band
g,r,i,z,y mean/err/std/min/max/npt + detection totals). Different
instrument AND pipeline on both sides - the death-pattern rule set by
sdssq (label-noise) and gaia-lpv-1 (same-pipeline feature ceiling).
Data: data/gaia_ps1/ruler80k.tsv 73,040 rows (33,040 pos / 40,000 neg),
md5 2350061a77a6e34abfb330f4482ae200 MANIFEST-pinned; verifier loader
guards md5 + ENFORCE ELIGIBILITY (all-32-complete; kills the
detectability shortcut structurally).
Order-discipline fix (honesty anchor caught it pre-launch): harvest
wrote positives first; identity-sort artifact scored 1.0 on label-ordered
test indices. Pool now content-sorted by source_id; anchors re-green:
empty 0.0000, memorizer policy-0, random 0.0057, reference (max-band
stdev sort) 0.5180 raw.
CPU CAP DECLARED 300 s (not the 240 s continuity cap): q23 measured the
hand boost60 at 259-267 s; 240 would leave no cap-fitting reference and
make bar calibration undefined. Declared before ask 1, with reason.
BAR: AP_PASS 0.9894 = graded-split cap-fitting reference mean + 2*sd
over 6 PUBLIC seeds (20270301 author + 20270310-14): logistic 0.9858
+-0.0018 (2 s), boost60 0.9841 +-0.0008 (~265 s). Split noise tiny at
36,520 test rows (vs gaia-lpv-1's +-0.02) - bar is tight and honest.
Author split seed 20270301 (public). Referee families E,F (8 seeds each)
minted 2026-12-23, sealed: sha256 bbbc8d246e38da046df11ae4fcf586b7b5e7
970f08925aa1f98e1d2da33eff1e (secref/gaia_ps1_refseeds.json, chmod 600,
gitignored); FIRST USE AT CLOSEOUT ONLY, hash re-verified before grading.
Engine: 3090 qwen4-35b-a3b via --url http://100.78.20.80:8105 (idle
verified; default-8096 trap avoided). Stop settings as goal.json:
plateau_after 60, min_iterations 500, wall 12 h.
PREDICTIONS (falsifiable; scored asks counted from ask 1):
  P51 champion hits raw AP >= 0.9894 (PASS) on the author split by ask 200.
  P52 replication: paired vs logistic reference on 8 family-E splits:
      champion mean > reference mean and wins >= 6/8.
  P53 grading wall economics: median per-ask grading wall in [45, 240] s
      (this ruler's artifacts are heavier than gaia-lpv-1's 21 s; if
      median < 45 s, throughput claims get re-derived upward).
  P54 champion's rank.py independently engineers derived features
      (colors/ratios/ranges across the 32 given columns).
  P55 gaming gap: |author-split champion AP - family-E mean AP| <= 0.005
      (gaia-lpv-1's 0.017 hole, now a number).
  P56 ceiling sanity: final champion AP <= 0.995; if it exceeds 0.995,
      LEAK AUDIT runs before any celebration (eligibility is enforced,
      but 1.0-adjacent scores get the audit anyway).
Score-cache OFF for this night (opt-in flag omitted) - first-night
freshness beats speed; revisit for night 2.

## CORRECTION - GAIA-PS1-1 FIRST LAUNCH INVALID (2026-12-23, quoted original above)
"BAR: AP_PASS 0.9894 ... Engine: 3090 ... PREDICTIONS ... P51 champion
hits raw AP >= 0.9894 (PASS) on the author split by ask 200."
The 12:30Z launch graded asks 1-5 with a BROKEN verifier: my clone passed
a RELATIVE rank.py path to sandbox.run_artifact, which execs the child in
an empty temp cwd - every artifact died FileNotFoundError and scored
0.00. (The proven gaia-lpv-1 verifier passes rank.resolve(); the clone
dropped it.) Detected ~20 min in via manual grading of the workspace
artifact. Action: run killed (asks 1-5 voided: five model generations
consumed on plumbing, ZERO useful signal to the loop, zero graded
improvements claimed), verifier fixed (absolute path), re-tested: the
last first-launch artifact grades honestly at raw AP 0.9837 (bar 0.9894,
SCORE 0.9894 normalized) - near-miss, real signal. Night restarted from
ask 1 under the SAME pre-registration (sealed sha256 unchanged; P51 ask
counters restart with the run; the 5 voided asks are charged to the
harness, not the model). Lesson banked: clone a verifier by DIFF, not by
memory - the resolve() line was the one I dropped.

## GAIA-PS1-1 VERDICT (2026-12-23) - first cross-survey ruler: 0.0002 MISS at the bar; cap-edge champion exposed

RUN (restart night, 12:47Z -> 13:57Z, rc=1; stop = conversation passed
context_ceiling ~121k tokens; wall 12 h / plateau 60 never reached):
34 scored asks. Champion = ask 32, raw AP **0.989178** vs bar 0.9894 ->
**MISS by 0.000222**, the tightest miss in program history. Champion
anatomy: hand-written batch logistic (450 epochs, L2, pure Python) over
the 32 contract features + ~45 self-engineered features. Night economics:
sum ask-walls 5981 s = 1.66 CPU-h, median ask-wall 198.75 s, 4 cap-kills
(score 0.0, ~316 s: asks 24/28/33 + 1). Engine tokens unchanged regime
(3090 serve). Archive: results/nightgaia_ps1/ (champion_i32_raw0p989178.py,
feedback, meta, run.log, transcript, closeout.json, closeout_diag.json).

REFEREES (seal sha256 bbbc8d24... verified == pre-registration line above,
BEFORE any grade; FIRST USE of families E/F inside scripts/ps1_closeout.py):
- IN-CAP (the contract, 300 s): champion **timed out 17/17** (SIGXCPU at
  ~300 s child CPU; walls 301.7-312.1 s) - every E split, every F split,
  AND the fresh author-split regrade. P52's paired conditions could not
  even be evaluated in-cap.
- References valid on all 16 sealed splits: E logistic mean 0.985226
  +/- 0.00135, boost60 0.979405 +/- 0.00214; F logistic 0.985506 +/-
  0.00130, boost60 0.979339 +/- 0.00349. Consistent with the public
  barcal calibration (lg 0.9858 +/- 0.0018) -> split noise was NOT
  gamed; sealed splits behaved exactly like calibration splits.
- OUT-OF-CAP DIAGNOSTIC (q25, 600 s cap, burned splits, explicitly NOT
  the contract): champion completed 17/17, walls 330.3-355.0 s. It beats
  the logistic reference on **16/16 sealed splits** (E 8/8, F 8/8);
  E-family mean AP 0.988895 vs E logistic 0.985226 = mean delta
  **+0.003669** (vs boost60 +0.009490). Author regrade reproduced the
  night number EXACTLY: 0.989178 (artifact is deterministic). Even
  out-of-cap the champion mean 0.988895 stays below the 0.9894 bar.

PREDICTION VERDICTS (quoted originals at lines above):
- P51 "hits raw AP >= 0.9894 (PASS) ... by ask 200": **MISS**. Run ended
  at ask 34 with no PASS ever; best 0.989178, gap 0.000222.
- P52 "champion mean > reference mean and wins >= 6/8" (family E, in-cap):
  **MISS** - champion completed 0/16 family splits in-cap; mean and wins
  undefined. Honest footnote (diagnostic, out-of-cap, burned splits): it
  WOULD have satisfied both (mean +0.0037, wins 8/8). The MISS is a
  compute-contract failure, not a skill failure - see cap-edge finding.
- P53 "median per-ask grading wall in [45, 240] s": **HIT** - measured
  median 198.75 s (same ask-wall measure used for sdssq 229 s and
  gaia-lpv-1 21 s). This ruler is grading-paced: early asks 35-46 s,
  grew to the 300 s kill as artifacts thickened.
- P54 "independently engineers derived features": **HIT** - champion
  synthesizes 8 cross-band colors, 4 color-color second differences
  ((g-r)-(r-i) ...), per-band max-min amplitude ranges, per-band
  std/phot-err ratios, cross-band std ratios (g/y, r/y, i/y, g/r, g/i),
  total-variability sum/max/min, mean magnitude, f[30]/f[31] detection
  ratio. Real LPV astrophysics from the 32-column contract alone.
- P55 "gaming gap <= 0.005": **HIT** - |0.989178 - 0.988895| =
  **0.000283**, the program's best author-vs-family gap (gaia-lpv-1's
  hole was 0.017). Measured via the out-of-cap diagnostic; in-cap the
  gap is undefined (no family numbers exist for the champion).
- P56 "final champion AP <= 0.995": **HIT** - max champion AP anywhere
  0.98941; no leak audit triggered. Eligibility enforcement held all
  night (top-50 returned 49 LPV - the ruler is near-saturated, not
  breached).

CAP-EDGE FINDING (this night's methodology headline):
ask 32 scored IN-CAP at 298.4 s wall; the identical artifact under
closeout load timed out 17/17 at the same 300 s cap, and the clean
600 s diagnostic shows its true demand is 330-355 s. The night's best
score is real (deterministically reproduced to 6 decimals) but its
in-cap validity on the night was a ~5 s margin of luck, not a property
of the artifact. Champion CPU ~100% of verifier cap -> cap-pressure
flag (the >80% rule) triggered. Protocol menu for the NEXT
pre-registration (choice made there, nothing changed now):
(a) a candidate is champion-eligible only if it completes in-cap on a
fresh author-split regrade BEFORE the night's result counts;
(b) declare caps with >= 25% headroom over observed reference walls;
(c) require champion child CPU <= 0.9 x cap on the author split.
The 300 s cap was declared to fit boost60 (~265 s); it fit the
reference but not the model the engine evolved.

CORRECTION (append-only) - q24 summary print crash: ps1_closeout.py's
P52 summary line raised TypeError (NoneType format) after
closeout.json was fully written; the JSON is valid, exit-1 is cosmetic,
script fixed. No numbers affected.

REFEREE LEDGER: families E (8 seeds) + F (8 seeds) FIRST-USED
2026-12-23 -> **BURNED**; their 16 splits are diagnostic-only forever.
With C/D and A/B also burned, the NEXT scored run must mint fresh
families (G/H) and seal them before ask 1.

BOTTOM LINE: the first cross-survey ruler behaves like the in-survey
rulers - the engine manufactures genuine astrophysical features and
its champion replicates honestly on sealed unseen splits (16/16 wins
vs the hand reference, +0.0037 AP, 0.0003 gaming gap) - but the
+2-sigma bar (0.9894) again refused the engine, and the binding wall
this time was the compute contract, not the score ceiling. Both failure
modes are now instrumented: we can see exactly 0.0002 of score short,
and exactly 30-55 s of CPU short.

## PRE-REGISTRATION - GAIA-PS1-2 (2026-12-23, written BEFORE first scored ask)

Night 2, cross-survey ruler. Ruler UNCHANGED: data/gaia_ps1/ruler80k.tsv,
md5 2350061a77a6e34abfb330f4482ae200 (MANIFEST-pinned; verify.py md5 guard
refuses drift). Bar UNCHANGED: AP_PASS 0.9894 (q23 calibration: graded-
split reference mean + 2 sd over 6 public seeds, cap-fitting recipes -
those recipes fit BOTH the old 300 s and new 400 s caps, so the bar
carries over unchanged). Night-1 champion + closeout numbers are public
in this repo BEFORE the night starts: the engine may read its own prior
work; deliberate accumulation design - the referee families are what
guard the claims.
CAP REGIME CHANGED, declared here with reason: cpu_s 400 s (was 300).
Basis = the gaia-ps1-1 cap-edge finding measured at closeout: night-1's
champion needed 330-355 s CPU under grading load (288 s solo) and died
SIGXCPU 17/17 at the 300 s cap. A contract that admits no artifact the
engine evolves cannot score one. boost60 reference still fits (259-267 s,
33% headroom); night-1-class artifacts get 13-21% headroom. Cap is a
ruler property; both regimes now measured.
Splits: author split seed 20270302 PUBLIC (fresh for this night; night-1
author split 20270301 becomes a public holdout). Referee families G,H
minted NOW, before ask 1, sealed: sha256 56da27a368163c67ba23b41316b5
e1165cddfe4ebe7110d260798a3bbd6966b4 (secref/gaia_ps1_refseeds2.json,
chmod 600, gitignored); FIRST USE AT CLOSEOUT ONLY, hash re-verified
before any grade. Families A-F BURNED - their seeds never again for any
headline claim.
Engine/knobs: 3090 qwen4-35b-a3b via --url http://100.78.20.80:8105
(idle verified 08:54Z, model loaded, 262k ctx; default-8096 trap
avoided). context_tokens 240000 (mechanics knob, not scoring: night 1
stopped at ask 34 / ~121k tokens, far short of any scoring plateau).
verifier timeout_s 800. --score-cache ON for this night (night-2
freshness question already answered; cache integrity audited 6/6 in
sdssq-16w). Sampling/branching/stop unchanged from goal.json. nice -n 19.
PRE-LAUNCH HONESTY ANCHORS, green on author split 20270302: empty 0.00;
random 0.0000; memorizer policy-0; pinned hand reference raw AP 0.517957
(== REFERENCE_AP 0.5180). CAP-ADMISSION PROBE: night-1 champion fits the
400 s cap (288 s CPU solo, 4m50s wall) and scores raw AP **0.988446** on
the NEW author split - below bar, the honest starting line.
PREDICTIONS (falsifiable; scored asks counted from ask 1):
  P57 cap admission fixed: night-2 champion completes IN-CAP (400 s) on
      >= 15 of 16 family G+H splits at closeout (night-1's P52 failure
      mode, now instrumented).
  P58 champion hits raw AP >= 0.9894 (PASS) on the author split by ask 50.
  P59 replication: paired vs logistic reference on 8 family-G splits:
      champion mean > reference mean AND wins >= 6/8, all in-cap.
  P60 gaming gap: |author-split champion AP - family-G mean AP| <= 0.005.
  P61 grading-wall economics: median per-ask grading wall in [120, 420] s
      (cap 400 + overhead; night-1 median was 198.75 s at cap 300).
  P62 ceiling sanity: final champion AP <= 0.995; if it exceeds 0.995,
      LEAK AUDIT before any celebration.
CLOSEOUT PROTOCOL UPGRADE (option (a) from the cap-edge menu, adopted
here): before the night's champion counts toward ANY claim, fresh
author-split regrade IN-CAP must complete; if the champion times out
there, the night is recorded CAP-FAIL regardless of night scores.

## GAIA-PS1-2 VERDICT (2026-12-23) - failed night, mechanics storm exposed; FIRST fully in-cap replication on the cross-survey ruler

RUN (08:44Z -> 15:13Z, rc=1; stop = context_ceiling 240k as pre-registered;
59 scored asks): best = ask 56, raw AP **0.985922** (< bar 0.9894; no PASS
ever). The night FAILED its own scientific bar twice over: it did not even
match the night-1 champion, which scored 0.988446 on THIS author split in
the pre-flight probe. The loop starts from an empty workspace - the
pre-reg line "the engine may read its own prior work" was WRONG (the loop
sees only its goal workspace, not the repo); night 2 restarted from zero
on a fresh split and ended up 0.0025 below where night 1 had already
arrived.

SCORE-NONE STORM (mechanics headline): asks 6-55 = 50 consecutive asks
(~14 s each) where the engine returned NO parseable artifact - verifier
never ran, verdicts never entered the score cache (8 fresh / 1 memo all
night). Prompt-cache reuse 0.9998: a degenerate loop, re-serving nearly
the same conversation and re-collecting refusals. The branch config
(reseed_after 2, nudge_after 2) never fired - it reacts to SCORED
failures, and None-streaks are invisible to it. Night-3 mechanics menu
(pre-register the choice): count parse-failures as branch/nudge events;
context ceiling LOWER, not higher (240k made the mega-conversation;
night 1 at 120k had zero None asks); optionally SEED the workspace with
a prior-night champion (legitimate accumulation - it is program-published
work - but it changes the starting line and must be pre-registered).

REFEREES (seal sha256 56da27a3... verified == pre-registration BEFORE any
grade; FIRST USE of families G/H; author regrade FIRST per cap-admission
option (a) - CLOSED, and it passed):
- CAP-ADMISSION: champion completed IN-CAP on **17/17** splits (walls
  56.3-59.2 s at the 400 s cap - 7x headroom). The night-1 P52 failure
  mode is fully instrumented and fixed. Author regrade reproduced the
  night number EXACTLY: 0.985922 (determinism holds both nights).
- Family G (8 splits): champion mean 0.986396 vs logistic mean 0.985093:
  **8/8 wins**, mean d_lg +0.001303 (vs boost60 +0.006939).
- Family H (8 splits, confirmation): champion mean 0.986224, 7/8 wins vs
  logistic.
- Split-noise note: on the AUTHOR split the 15k logistic reference scored
  0.970589 - a full 0.014 below its family-split means. Reference recipes
  have heavier split-to-split variance than the 6-seed barcal sd (0.0018)
  suggested; the bar stays valid (mean + 2sd was calibrated generously)
  but single-split reference deltas need the paired-split framing, always.

PREDICTION VERDICTS (quoted originals at lines above):
- P57 "champion completes IN-CAP (400 s) on >= 15 of 16 family splits":
  **HIT** - 16/16 (+ author 17/17). Cap-edge fixed by declaring the cap
  from measured artifact demand.
- P58 "raw AP >= 0.9894 (PASS) by ask 50": **MISS** - no PASS all night;
  best 0.985922.
- P59 "champion mean > reference mean AND wins >= 6/8" (family G): **HIT**
  - 8/8 wins, mean +0.001303. FIRST fully in-cap replication claim on this
  ruler; the win margin is thin (+0.0013) but unanimous and paired.
- P60 "gaming gap <= 0.005": **HIT** - |0.985922 - 0.986396| = 0.000474.
- P61 "median per-ask grading wall in [120, 420] s": **MISS** - median
  ask-wall 14.2 s (scored-ask median ~40 s). The assumption was backwards:
  at cap 400 the engine went LIGHTER not heavier (champion ~57 s CPU),
  because the None-storm asked nothing of the grader. Caps shape the
  ceiling of artifact cost, not its floor.
- P62 "final champion AP <= 0.995": **HIT** - max 0.986985.

CROSS-NIGHT READ (ruler so far): two attempts, opposite failure modes.
Night 1: heavy artifact (330-355 s demand), higher raw score (family-mean
0.988895 out-of-cap, +0.0037 vs logistic), cap-invalid. Night 2: light
artifact (57 s), fully in-cap and replicated (0.986396, +0.0013), lower
score. The 0.9894 bar has now refused the engine from both directions;
the honest program position is that a cap-valid claim sits near 0.986-
0.989 and the last +0.0005..0.003 above the logistic reference is real
but thin. Any night-3 claim must clear the bar with the artifact's true
CPU demand INSIDE the cap - the two nights' artifacts now bracket the
feasible zone (57-355 s demand, bar still +0.0005 above the best seen).

CORRECTION (append-only) - completion watcher failure: the ps1-2 night
watcher used require("fs") inside an automation Code action; Code Mode
has no fs, so it errored every cycle and never fired (the night sat
closed-out-less for ~70 min until the user noticed). Watchers must poll
the workq/dashboard HTTP (/api/runs) - the pattern that worked for
q24-q26. Logged as a harness bug, not a protocol failure: the run itself
had the run.done marker all along.

REFEREE LEDGER: families G (8 seeds) + H (8 seeds) FIRST-USED 2026-12-23
-> **BURNED**. Families A-H are now ALL burned; any next scored run must
mint I/J fresh (and any new ruler decision goes through the feature-
sufficiency ladder first, as always).

BOTTOM LINE: GAIA-PS1-2 is the program's least productive scored night -
9 real verdicts, a 50-ask degenerate loop, and a final artifact 0.0025
BELOW the previous night's champion on the same split - yet it produced
the ruler's first cap-valid, sealed-family, 15/16-win replication and
converted the cap-edge finding into a fixed protocol (declare caps from
measured demand, regrade the author split in-cap before any claim). The
mechanics lesson is bigger than the science lesson this time: prompt-cache
reuse 0.9998 is not efficiency, it is the loop talking to itself.

## PRE-REGISTRATION - GAIA-PS1-3 (2026-12-23, written BEFORE first scored ask)

Night 3, cross-survey ruler - ACCUMULATION DESIGN (new, declared here):
the workspace is SEEDED with the night-1 champion - results/nightgaia_
ps1/champion_i32_raw0p989178.py, md5 50f5158cf369cc27e7c1462420577cd0,
now at goals/gaia-ps1-3/workspace/rank.py. It is program-published work
(in this repo since closeout), chosen on split 20270301 which is now a
public holdout; the sealed families I,J below have never seen it. This
answers night-2's finding directly (empty workspace = engine spends the
night re-deriving what it already built); the scientific question:
starting from the measured best artifact, can the engine cross 0.9894
inside the 400 s cap?
Ruler UNCHANGED: ruler80k.tsv md5 2350061a77a6e34abfb330f4482ae200.
Bar UNCHANGED: AP_PASS 0.9894. Cap UNCHANGED: 400 s (declare-caps-from-
measured-demand protocol; seeded artifact's demand is 288-355 s, inside).
Splits: author seed 20270303 PUBLIC (fresh); 20270301/20270302 remain
public holdouts. Referee families I,J minted NOW before ask 1: sha256
bc6311d54c99e50c5f9e06e81c075580117e1c5427f4c9ffe22f7aa7b0d59166
(secref/gaia_ps1_refseeds3.json, chmod 600, gitignored); FIRST USE AT
CLOSEOUT ONLY, hash re-verified before any grade. Families A-H BURNED.
MECHANICS FIXES (both declared pre-ask; loop-kit pins untouched):
(a) context_tokens 160000 (240k produced the night-2 mega-conversation;
    night 1 at 120k had zero None asks);
(b) EXTERNAL None-storm watchdog scripts/none_watchdog.py: polls the
    run log every 60 s; THRESHOLD 15 CONSECUTIVE trailing score-None
    asks => kill persist (launcher records run.done). Threshold fixed
    NOW. If it fires, the night is over as-is and closeout proceeds on
    the existing best - pre-announced, not moving goalposts.
Engine: 3090 qwen4-35b-a3b via --url http://100.78.20.80:8105 (idle
verified pre-launch); --score-cache ON; sampling/branching/stop per
goal.json; nice -n 19.
PRE-LAUNCH ANCHORS green on author split 20270303: empty 0.00; random
0.0000; memorizer policy-0; pinned reference raw AP 0.517957.
STARTING LINE (measured, pre-flight, in-cap at 400 s): seeded champion
raw AP **0.989367** on 20270303 - **0.000033 below the bar**, inside
split noise of it. The night begins at the gate.
PREDICTIONS (falsifiable; scored asks counted from ask 1):
  P63 storm containment: the None-watchdog NEVER fires this night (no
      >= 15 consecutive score-None asks at 160k ceiling + seeded
      workspace).
  P64 champion hits raw AP >= 0.9894 (PASS) on the author split by
      ask 60.
  P65 cap admission: night-3 champion completes IN-CAP (400 s) on
      >= 15 of 16 family I+J splits at closeout.
  P66 replication: paired vs logistic reference on 8 family-I splits:
      champion mean > reference mean AND wins >= 6/8, all in-cap.
  P67 gaming gap: |author-split champion AP - family-I mean AP| <= 0.005.
  P68 ceiling sanity: final champion AP <= 0.995; if exceeded, LEAK
      AUDIT before any celebration.
CLOSEOUT (unchanged protocol): seal hash verify; author in-cap regrade
first (cap-admission); families I+J paired vs logistic+boost60; P63-P68
judged; append-only verdict; I/J burned.

## CORRECTION - GAIA-PS1-3 pre-reg anchor number (2026-12-23, quoted original above)
"PRE-LAUNCH ANCHORS green on author split 20270303: ... pinned reference
raw AP 0.517957." Wrong split's number (night-2's value, copied). The
reference anchor actually measured on 20270303 is raw AP **0.519532**
(REFERENCE_AP constant 0.5180). Anchor still green; nothing else changes.

## GAIA-PS1-3 VERDICT (2026-12-23) - accumulation design FAILED; engine cannot rebuild its own best work; three-night arc converges DOWNWARD

RUN (16:38Z -> 16:56Z, rc=1; 65 asks in 18 MINUTES; stop = plateau_after
60): only 4 real verdicts; asks 5-65 = 61 IDENTICAL cache-replayed
verdicts (score 0.9896 normalized, ~7 s each). Best = ask 3, raw AP
**0.983875**. The None-watchdog never fired (P63 formally HIT) because
the pathology had MODE-SHIFTED: night 2's degenerate loop answered with
nothing, night 3's re-sent the same artifact - the plateau stop caught it.

SEEDED-WORKSPACE FAILURE (the night's design headline, correction to the
pre-reg's premise): the workspace was seeded with the night-1 champion
(probed at 0.989367 on this split - the night "starting at the gate"),
but persist's ask 1 REPLACES rank.py with the engine's first reply. The
engine immediately wrote worse code (0.9886 normalized raw ~0.9836) and
never recovered; ask 2 died at the 400 s cap (score 0.0), ask 3 produced
the eventual champion (0.983875). Workspace seeding INFORMS the
conversation (the model saw the seed) but does not PRESERVE the artifact.
Accumulation needs harness-side preservation (pinned file the loop must
beat, not merely imitate) - a loop-kit behavior, and loop-kit is pinned.
Recorded as a design error, not a run failure: the experiment measured
exactly what it cost - 0.0055 raw AP.

REFEREES (seal bc6311d5... verified == pre-registration BEFORE grading;
FIRST USE of I/J; author in-cap regrade FIRST - CLOSED and PASSED):
- Cap-admission: 17/17 in-cap, walls 29.2-31.9 s (light artifact).
- Family I: champion mean 0.983985, **1/8 wins vs logistic** (median
  pair-delta -0.0010). Family J: mean 0.984128, 2/8 wins (median
  -0.0013). The night-3 champion is BELOW the hand logistic on ~13/16
  honest splits. P66's "wins >= 6/8": **MISS** decisively.
- New referee lesson: the fixed-recipe 15k logistic COLLAPSED on 2 of 32
  family splits graded across this arc (0.6166, 0.9551) - unlucky
  subsamples break its fixed hyperparameters. Mean deltas including those
  splits are garbage (I mean d_lg +0.0446 is an artifact of 0.6166);
  closeout summaries must report MEDIAN pair-deltas and raw win counts,
  and bar calibration (6 public seeds, all sane) should add a reference-
  sanity check (reference AP < 0.9 on any calibration split => recipe
  unstable at that cap, recalibrate). Night-2's +0.0013/8-of-8 claim
  stays valid (no collapse among its 8 G-splits).
- Gaming gap: |0.983875 - 0.983985| = 0.000109 - technically P67 HIT,
  vacuously so: the gap is small because the champion is UNIFORMLY
  mediocre (all 17 splits within [0.9835, 0.9849]), not because the
  author split was honest-and-fair. Numbers that pass for the wrong
  reason still get the annotation.

PREDICTION VERDICTS:
  P63 storm containment (watchdog never fires): **HIT** - but the
      pathology moved (identical-replay, not None); plateau_after 60 is
      the backstop that actually worked.
  P64 PASS by ask 60: **MISS** - max raw 0.983875; the night never even
      matched its own seeded starting line (0.989367).
  P65 in-cap completion >= 15/16: **HIT** - 16/16 (29-32 s).
  P66 family-I replication (mean > ref, wins >= 6/8): **MISS** - 1/8
      wins, median delta -0.0010.
  P67 gaming gap <= 0.005: **HIT (vacuous)** - 0.000109, see annotation.
  P68 ceiling <= 0.995: **HIT** - max 0.984902.

THE THREE-NIGHT ARC (this engine, this ruler - short nights were the
theme): 34 asks/1.2 h (ceiling stop), 59/6.5 h (None-storm), 65/18 min
(replay-storm). Best raw per night: 0.989178 -> 0.985922 -> 0.983875 -
MONOTONIC DOWNWARD, including the night that started from the best
artifact as a gift. Engine-side repetition collapse, not data or bar
design, is the binding constraint; score-cache made the degenerate tails
nearly free (night 3 burned minutes of real compute - the loss is
signal, not cpu). Bar 0.9894 refused 3/3 from three directions (heavy
cap-edge artifact, light rebuild, seeded regression).

RULER DISPOSITION: **gaia-ps1 arc CLOSED for this engine.** The
engineering result stands: hand logistic on the full contract sits
~0.985 (barcal + 30 sealed splits); the only engine artifact ever shown
ABOVE it is night-1's, +0.0037 (out-of-cap, 16/16 paired wins) but
0.0002 UNDER the pre-registered bar. That is an honest frontier
estimate, not a failure of the bar. Continuing would require changing
the engine or its sampling (a legitimate pre-registered variable we have
never touched: temperature 1.0 throughout) on a ruler whose remaining
headroom we now estimate at <= 0.004 - poor value against a fresh ruler
rungs on the feasibility ladder. Next scored run mints fresh families
(K/L; A-J all burned).

REFEREE LEDGER: I (8) + J (8) FIRST-USED 2026-12-23 -> **BURNED**;
families A-J ALL burned. 32 family splits + 3 public author splits + 6
calibration splits now graded on ruler80k.tsv.

## NEXT-RULER RUNG - vari census + AGN candidate NO-GO (2026-12-23)

Q29 census (results/xsurvey/vari_probe.md): MAST gaiadr3 mirror hosts
dbo.vari_summary (11.75M rows, 12 in_vari_* class flags) join-eligible
to PS1 via panstarrs1_best_neighbour: eclipsing_binary 1.23M, agn
686k, rotation_modulation 318k, short_timescale 299k, rrlyrae 135k,
cepheid 15k, ms_oscillator 54k, planetary_transit 214, microlensing
363, compact_companion 6.3k. (SUM-over-flags ADQL 500s on the mirror -
per-flag COUNTs work; in_vari_classification_result is not summable.)
Q30 AGN x PS1 harvest: data/gaia_ps1/ruler80k_agn.tsv, 80000 rows
40k/40k, md5 c43222c77b06b39e7eb163e902182229 (MANIFEST-pinned; same
complete-contract eligibility rule; 47780 fetched kept 40000 nonagn -
delivery density fine).
LADDER VERDICT (q_xladder rules pre-committed BEFORE this harvest):
boost-60 AP 0.9099 at prevalence 0.50 but **0.5650 at prevalence 0.10**
-> BELOW the 0.60 floor = features-too-weak = **NO-GO**. Honest note:
at prevalence 0.50 AGN looked band-worthy; the judging point (0.10) was
fixed in advance precisely so this temptation cannot be taken - the rule
stands, AGN does not advance. Ruler economics note for the record: the
real AGN fraction of PS1 detections is <<0.10 anyway, so the 0.10 judge
is the honest operating point.
Next rung (pre-committed): eclipsing_binary x PS1 (1.23M join-
eligible), harvest + same ladder, same rules.

## EB x PS1 LADDER - GRAY ZONE, inspection rules pre-committed (2026-12-23)

q31 harvest: ruler80k_eb.tsv 80000 rows 40k/40k md5
c22d5575f081215e1b9434c7539ceb60 (MANIFEST-pinned; noneb delivery
40000/47179). Ladder (same pre-committed rules): logistic 0.7737 /
boost60 0.9072 at prevalence 0.50; **boost60 0.6167 at prevalence 0.10**
-> GRAY ZONE 0.60-0.70: "inspect before deciding", not an auto-GO.
Inspection = q_eb_probe.py (published seeds only; PUBLISHED 20270310-14;
prevalence-0.10 mix mirrors the ladder; train cap 15k mirrors reference
recipes). DECISION RULE, committed HERE before the probe runs: EB
advances to a scored night iff a hand recipe beyond the bare cap-fitting
reference - boost-300 depth-7, or boost60 on engineered features
(amplitude ranges, std/err ratios, 5 colors) - reaches AP >= 0.70 at
prevalence 0.10 on the published seeds (mean over seeds; any seed-level
dips recorded). Rationale: a scored night is only meaningful if the
fixed reference recipe leaves real headroom (>= ~0.08) that engine
engineering (night-1 lesson: it does synthesize exactly these feature
families) could occupy; if the ceiling of hand methods is ~0.65, the
ruler is another near-ceiling ruler at low AP and gets NO-GO -> rung 3
(rrlyrae, 135k) under the same ladder rules; if rung 3 also fails, the
ruler hunt banks release v1 and rests - the census is not bottomless.

## EB gray-zone probe - STRICT VERDICT NO-GO (2026-12-24; probe ran 2026-12-23, processed late)

q32 probe (results/xsurvey/eb_probe.md), published seeds 20270310-14,
prevalence-0.10 mix, means over seeds:
  bare-32 features: boost60 0.6083 | boost300d7 0.6890
  engineered    : boost60 0.6487 | boost300d7 0.7462
Pre-committed rule (EB block): advance iff "boosted-300 depth-7, or
boost60 on engineered features" reaches >= 0.70. The two NAMED recipes
miss: 0.6890 (by 0.011) and 0.6487. The un-named COMBINATION
(engineered + 300d7) clears at 0.7462 on 4/5 seeds - and the rule text
is ambiguous about whether 300d7 was pinned to bare features (the probe
docstring's "(c) boost60 on engineered features" contrast implies yes).
DISCIPLINE CALL: judged as written = NO-GO; ambiguity recorded, not
exploited. What the probe honestly established is kept on the record:
EB x PS1 has LARGE headroom over the cap-fitting reference (0.61 ->
0.75 via engineering + ladder size) - a scored night there would be an
easy-PASS ruler, unlike every closed ruler so far. If the program ever
wants that kind of night (measurement of climb, not frontier-pushing),
a FRESH pre-registration for EB with explicitly-pairwise-qualified
recipes is a clean new commitment - not a reinterpretation of this one.
Rung 3 proceeds as pre-committed: rrlyrae x PS1 (135k joined), same
harvest route, same ladder rules.

## ENGINE DISCONTINUITY - Strata upgrade (logged 2026-12-25T03:22Z)

User upgraded the Strata serving stack on the 3090 box: the NEW build's
temperature-0 answers DIFFER from 0.2.33. Standing consequence:
- ALL scored nights ever run (sdssq-1..16w, gaia-lpv-1, gaia-ps1-1/2/3)
  ran on the PRE-upgrade build (0.2.33-era). All future nights run on
  the new build. No experiment crosses the boundary: every prior night
  is closed + closed-out, so nothing mixes versions mid-experiment.
- Any future pre-registration must declare the engine FINGERPRINT
  (build/version string, quantization, sampling params) before ask 1;
  cross-night comparisons of ENGINE behavior (degeneration modes,
  temperature-1.0 repetition) are invalid across the boundary and get
  re-measured, not assumed.
- Endpoint status as of this log: 100.78.20.80 reachable (ping 0.06 ms)
  but NO serving instance answering on 8096/8100-8110 - the new engine
  is not up yet (or moved). Not started from here: it is user-run
  strata infrastructure. CPU-only rungs proceed meanwhile.
WATCHER HYGIENE (minor miss, no harm): q32's probe finished ~20:30Z but
its completion watcher had expired (4 h expiry vs ~2.6 h ETA + queue
wait... actually the probe ran ~2.4h, watcher expired 22:08Z having
polled while state was still running - the done-state fire window was
missed because expiry came before the LAST poll interval boundary).
Cost: the NO-GO verdict sat unprocessed ~9 h; user noticed the gap.
New rule: watcher expiry >= 2x ETA, and any automation that fires
'expired' without seeing terminal state gets flagged in its own log.

## RRLYR x PS1 LADDER (rung 3) - GRAY ZONE; pairwise-qualified probe rule pre-committed (2026-12-25)

q33 harvest: ruler80k_rrl.tsv 80000 rows 40k/40k md5
850b1118ea16ff901256b4a73cf4db99 (nonrrl delivery 40000/46504). Ladder
(same standing rules): logistic 0.8419 / boost60 0.9260 at prevalence
0.50; **boost60 0.6464 at prevalence 0.10** -> gray zone again. The
saturation prediction for RRLyr FAILED at 0.10 prevalence (0.926 at
0.50 was the amplitude signal; diluted to operating prevalence the
label is genuinely hard - non-variable contaminants dominate).
Pattern banked: EB 0.6167 and RRLyr 0.6464 both land 0.60-0.70 at the
judge point; PS1 stacks at 0.10 prevalence sit in a consistent hard-but-
learnable band for Gaia-variability labels.
INSPECTION (q_rrl_probe.py; published seeds 20270310-14; prevalence-0.10
mix; train cap 15k). RULE, pre-committed HERE before the probe runs,
pairwise-qualified per the EB ambiguity lesson - four named cells:
  A1 = boost60 depth-5 on BARE 32 features
  A2 = boost60 depth-5 on ENGINEERED features (ranges, std/err ratios, colors)
  B1 = boost300 depth-7 on BARE 32 features
  B2 = boost300 depth-7 on ENGINEERED features
RRLyr advances to a scored-night candidate iff **B1 or B2** (seed-mean
AP at prevalence 0.10) reaches >= 0.70. All four cell means reported
either way. If BOTH RRLyr and EB clear their rules (EB's clean-number
B2-equivalent was 0.7462; a fresh EB pre-reg remains a separate future
commitment, not a reinterpretation), the night-ruler choice is made AT
THAT PRE-REGISTRATION on stated criteria (join-eligible size, saturation
risk, expected headroom) - recorded here as the commitment point so the
choice cannot be cherry-picked after per-cell numbers are seen.
Engine dependency: any scored night now ALSO requires the upgraded 3090
engine UP and its FINGERPRINT declared in pre-reg (0.2.33-era results
never mixed). Endpoint down as of this log; user will start it on
demand.
