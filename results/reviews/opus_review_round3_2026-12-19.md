# External review round 3 — Claude Opus (2026-12-19): audit of the E1/E2 evidence layer

Reviewer: Claude Opus, third round, run by the author against the
pinned bundle (`/tmp/opencode/external_review/bundle3.md`, 36 files,
md5 manifest; protocol `review/EXTERNAL_REVIEW_ROUND3.md`). Notes
pasted by the author, unedited; tables converted from the reviewer's
terminal output. Reviewer's own scripts: p4.py, boot.py, e1.py in its
scratchpad (numbers independently reproduced; see finding 8 table).
Author remediation follows at the bottom.

---

I re-ran the numbers on the 20261222 and 20261221 splits, reran the calibration suite and the hypergeometric script, and read both E2 transcripts.

Findings

1. FIX-BEFORE-PUBLISH: the headline E2 result D−A mostly measures the starter code, not the disclosure. Arm D started with the arm-B artifact plus the disclosure; arm A started with nothing. I measured paired differences on the 20261222 train half, in the same shape as P4:

┌──────┬────────┬──────────────────┐
│ pair │  mean  │      95% CI      │
├──────┼────────┼──────────────────┤
│ D−A  │ +0.047 │ [+0.025, +0.076] │
├──────┼────────┼──────────────────┤
│ B−A  │ +0.042 │ [+0.020, +0.071] │
├──────┼────────┼──────────────────┤
│ D−B  │ +0.005 │ [−0.002, +0.013] │
└──────┴────────┴──────────────────┘

- About 90% of D−A is already in B−A. The part that comes from the disclosure is D−B, and its CI includes zero. That is the same result as E1/E1b, now on a second model.
- One caveat: about half of this half-split was in test4, so B was partly selected on it, which favours B. D−B may therefore be understated, but it still isn't shown to be positive.
- The behavioural result is unaffected: D had the fusion structure at ask 1, and A never built it.
- Fix: report B−A and D−B next to D−A, and call the contrast "starter plus disclosure vs cold". README:126 and the FINDINGS E2 verdict both need this.

2. FIX-BEFORE-PUBLISH: P4's direction prediction failed, and the record doesn't say so.
- The prediction was "D's clean figure expected below its test-half figure". The result was clean 0.9764 against test 0.9569. It still fails after adjusting for prevalence (0.943 test, 0.968 clean).
- The verdict says "P4 recorded before knowing outcomes", and commit be63139 says "P1–P4 all met".
- The control rows do explain the reversal as a property of the subset: all four artifacts gain between +0.018 and +0.029 on this half. The record doesn't mention that part of this "easier" effect is simply higher prevalence (0.2728 on train vs 0.2494 on test).
- Fix: mark P4's direction as failed, then give the explanation as what it is, a post-hoc account.

3. FIX-BEFORE-PUBLISH: the "≤1% ancestor exposure" bound in E1b is inverted.
- 623 of the 1,239 train4 stars (50.3%) were in test3, so goal-3 selection of the champion (B's and D's ancestor) used their DR2 labels.
- A 0.7% DR2→DR4 flip rate means those DR2 labels almost always equal the DR4 labels. So about 50% of E1b is ancestor-exposed, not ≤1%.
- E1b is free of direct selection for B and D, but only E1's 603 stars are clean of the lineage. In the D−B pair most of this bias cancels, because B and D share the lineage. The absolute levels may be inflated.

4. FIX-BEFORE-PUBLISH: the grading call shape changes the paired results, and P4 doesn't state which shape it used.
- P4 (and likewise E1/E1b) is reproduced only by calling rank(train_half, train_half), i.e. the graded curves are also in the fit set.
- holdout_clean.md says this "only lifts levels, not pairings". That is false. On the 20261222 train half:

┌────────────┬───────────────────┬──────────────────┐
│    pair    │ rank(train,train) │ rank(test,train) │
├────────────┼───────────────────┼──────────────────┤
│ D−B        │ +0.0052           │ +0.0027          │
├────────────┼───────────────────┼──────────────────┤
│ author D−B │ +0.0036           │ +0.0016          │
├────────────┼───────────────────┼──────────────────┤
│ D−A        │ +0.048            │ +0.050           │
└────────────┴───────────────────┴──────────────────┘

- The shift is about half the size of the D−B effect.
- Fix: state the call shape and report both.

5. FIX-BEFORE-PUBLISH: the derived raw scores for asks 2–9 are wrong.
- The record says "~0.943–0.945".
- Inverting the normalisation, (AP−0.2494)/0.7026, on the logged scores gives:
  - asks 4 and 7: 0.9087
  - asks 2, 5 and 8: 0.9370
  - ask 6: 0.9356
  - asks 3 and 9: 0.9436
- The true range is 0.909–0.944. Ask 1 (0.9429) is correct, and it equals the starter (0.9423).

6. FIX-BEFORE-PUBLISH: the launch-gate record contradicts itself.
- A "PENDING name gate" line, added in 70f2347 and never removed, requires the model name qwen4-35b-a3b-ab and says a mismatch voids the launch. But 6568171 had already set the name to qwen4-35b-a3b.
- The truncation smoke test is logged as "19:24–19:26" in commit 7c368cc, whose timestamp is 19:24:24. That is the same second as the stated D launch. The window ends after its own commit and would overlap D's asks 1–2 on an engine that serves one request at a time (parallel 1).
- Ask 1 has cache_n=0, so the smoke prompt didn't leak into D through the prompt cache. The window label is most likely wrong.
- The run logs carry no timestamps. The stated launch times appear to be derived, but they are consistent with log mtime minus the summed wall times.

7. FIX-BEFORE-PUBLISH: E2's wording goes beyond the evidence.
- The verdict calls Qwen4 "a second, much larger model", and the design log says "35B-MoE/GPU vs small-model/CPU". Both contradict the launch gate's own "NOT a smaller model" and the protocol's rule of no capability ranking.
- "Cold search stalling far below the bar" isn't supported. A's best came on its last ask (ask 36, a new maximum), after 0.9187 → 0.916 → 0.9196 → 0.9274 on that lineage. A was still improving when the budget ran out, so P3 holds only for 36 asks.
- README:126 says the contrast "survives everywhere". For the program model, A was never graded on clean labels (holdout_clean.md says so), so "everywhere" is one clean half for one model.

8. NICE-TO-HAVE: the scripts behind P4 and E1b aren't committed, and B−ref is borderline significant.

┌───────────┬─────────────────────────────────────┬────────────────────────────┐
│  number   │               my run                │          recorded          │
├───────────┼─────────────────────────────────────┼────────────────────────────┤
│ E1        │ +0.0032 [−0.0109, +0.0199]          │ same (exact match)         │
├───────────┼─────────────────────────────────────┼────────────────────────────┤
│ P4 D−A    │ mean +0.0473, CI [+0.0250, +0.0757] │ [+0.0258, +0.0747]         │
├───────────┼─────────────────────────────────────┼────────────────────────────┤
│ E1b D−B   │ +0.0055 [−0.0037, +0.0154]          │ +0.0056 [−0.0034, +0.0158] │
├───────────┼─────────────────────────────────────┼────────────────────────────┤
│ E1b B−ref │ +0.0377 [+0.0013, +0.0762]          │ +0.0380 [+0.0035, +0.0743] │
└───────────┴─────────────────────────────────────┴────────────────────────────┘

The B−ref lower bound moves with the resampling draw, so "lower rungs transfer significantly" is borderline. Commit the scripts.

9. NICE-TO-HAVE: two gaps in the arm A/D records.
- Arm A had 5 of 36 asks score 0.0; arm D had none.
- The retained transcript keeps only branches b9–b11, so you can't tell whether these were empty content (reasoning used up the 8192-token budget, which would shrink A's effective budget) or ordinary failures. Record the failure class for each ask.
- D's log has no stop line. The record says it "stopped by pass-freeze", but persist.py:690 actually stops with "verifier passed" at the end of the round, and no freeze ask happened.

10. NICE-TO-HAVE: leftover text.
- The xmodel verify.py comment at lines 64–69 still says "THE CLIMB BAR… NO ask ever sees pass-feedback", which is false for E2.
- The calibration output still says "seal does not block".
- The published round-1 review still lacks finding 4: the numbering goes 3 → 5.

11. Verified clean:
- Pre-registration order is correct:
  - predictions committed 17:49:05
  - amendment 18:09:50
  - gate 19:23:52
  - D launched ~19:24:24, A launched 20:24:18
  - verify.py and the seeds unchanged since 18:05:52
- Seeds:
  - A's seed has no recipe.
  - D's seed labels the old numbers as "previous label generation" and gives today's 0.9565.
- Arm D:
  - ask 1 of b0 has Family A/B, rank-average fusion and a logistic model on pseudo-labels
  - PASS at 0.956904
  - the freshly reseeded b3 passed on its first ask
- Arm A:
  - 36 asks, no pass, best 0.900973
  - best artifact is 109 lines
  - no fusion, pseudo-label or logistic code in the best artifact, in any of the 11 workspace files, or in the retained replies
- P4 values reproduce exactly with rank(train,train): D 0.976351, A 0.928312, B 0.971199, author D 0.974810.
- Verifier feedback uses test labels only, so the clean-half premise holds for the new artifacts.
- Regression spot-checks pass:
  - both hypergeometric tests are correctly paired
  - ALL ANCHORS HOLD, and the label-file oracle now fails at the file layer (open undefined)
  - STARTER rule 5 is updated
  - MANIFEST and the 2,478-row split CSV are present
  - the email is absent
  - the sessions wording is fixed

Checklist (protocol items)

┌────────────────────────────────┬──────────────────────────────────────────────────────────────────────────────┐
│              Item              │                                    Status                                    │
├────────────────────────────────┼──────────────────────────────────────────────────────────────────────────────┤
│ 1. E1b definitional claim      │ Partial: direct-feedback claim holds; the exposure bound is wrong (3)        │
├────────────────────────────────┼──────────────────────────────────────────────────────────────────────────────┤
│ 2. Triangulated D−B            │ E1 exact; E1b reproduces with small CI drift (8); call-shape claim false (4) │
├────────────────────────────────┼──────────────────────────────────────────────────────────────────────────────┤
│ 3a. Pre-registration order     │ Clean; the gate text contradicts itself (6)                                  │
├────────────────────────────────┼──────────────────────────────────────────────────────────────────────────────┤
│ 3b. Seeds                      │ Clean                                                                        │
├────────────────────────────────┼──────────────────────────────────────────────────────────────────────────────┤
│ 3c. Arm D claims               │ Clean, except the derived raws (5) and the stop reason (9)                   │
├────────────────────────────────┼──────────────────────────────────────────────────────────────────────────────┤
│ 3d. Arm A claims               │ Clean, except "stalling" (7)                                                 │
├────────────────────────────────┼──────────────────────────────────────────────────────────────────────────────┤
│ 3e. Derived ask-1 value        │ Ask 1 correct; asks 2–9 wrong (5)                                            │
├────────────────────────────────┼──────────────────────────────────────────────────────────────────────────────┤
│ 3f. Subset-difficulty controls │ They do explain the reversal; P4 is still a failed prediction (2)            │
├────────────────────────────────┼──────────────────────────────────────────────────────────────────────────────┤
│ 3g. P4 D−A                     │ Reproduced; mostly starter effect (1)                                        │
├────────────────────────────────┼──────────────────────────────────────────────────────────────────────────────┤
│ 4. Wording                     │ Fails (1, 7)                                                                 │
├────────────────────────────────┼──────────────────────────────────────────────────────────────────────────────┤
│ 5. Regression                  │ Clean, except round-1 finding 4 still missing (10)                           │
└────────────────────────────────┴──────────────────────────────────────────────────────────────────────────────┘

Verdicts

- Science: fix findings 1–7 before publishing. They are all record and wording fixes; none needs a new run. The behavioural replication holds; the score-level "disclosure" gain still isn't shown on clean labels, for either model.
- loop-kit: not re-audited (unchanged since pin-9476391).

My grading scripts are in /tmp/claude-1000/s/644785108432/scratchpad/ (p4.py, boot.py, e1.py).

---

## Author triage — round-3 remediation (2026-12-19)

Findings 1-7 applied: (1) E2 score contrast restated as
"starter+disclosure vs cold" with B−A and D−B alongside D−A (both
call shapes, `scripts/holdout_bothsides.py`, `results/holdout_bothsides.txt`);
(2) P4 direction clause marked FAILED, prevalence-adjusted numbers
given, control explanation labeled post-hoc; (3) E1b ancestor
exposure corrected: ~50% of the E1b clean set were in goal-3's test
half (exact census in holdout_bothsides.txt), the ≤1% bound was
inverted, pair-level bias noted as mostly cancelling for the shared
lineage; (4) call-shape claim retracted, both shapes reported;
(5) derived ask raws fixed (0.909-0.944); (6) launch-gate stale
PENDING line removed, smoke window corrected; (7) wording de-ranked
(no capability ranking; "stall" bounded to the 36-ask window;
"survives everywhere" replaced with the actual one-clean-half
statement). Nice-to-haves 8-10 applied: grader scripts committed,
failure-class gap disclosed, stale comments fixed, round-1 finding-4
gap marked honestly (text never recovered). [ROUND-4 correction:
that last clause was FALSE - the round-4 reviewer recovered finding
4's text verbatim from its round-1 output; it has been restored in
the round-1 review under a one-line provenance note, per the
process ruling that review bodies get no author commentary inline.]
