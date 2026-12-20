# External review round 4 — Claude Opus (2026-12-19): regression audit of the round-3 remediation

Reviewer: Claude Opus, fourth round, run by the author against the
pinned bundle (`/tmp/opencode/external_review/bundle4.md`, 13 files,
md5 manifest; protocol `review/EXTERNAL_REVIEW_ROUND4.md`). Notes
pasted by the author, unedited; table converted from the reviewer's
terminal output. Reviewer re-ran the grader (byte-identical output)
and re-derived the exposure census independently. Author remediation
follows at the bottom.

---

I checked all 13 md5s against disk and they match. I re-ran scripts/holdout_bothsides.py and its output is byte-for-byte the same as the committed results/holdout_bothsides.txt. The 623/1,239 exposure census also matches what my own round-3 split code gives.

Findings

1. FIX-BEFORE-PUBLISH (new error): the corrected verifier comment misstates the stop rule.
- Both xmodel verify.py files now say E2's pass-feedback is "matching goal 8's arm-D regime". It isn't:
  - goal 8 sets "stop": {"min_iterations": 40}, so it kept asking after passes, with freeze nudges;
  - neither E2 goal.json sets min_iterations, so persist.py:689 stops at the end of the first round that contains a pass.
- E2's arm D therefore measured time to first pass (12 asks), not goal 8's steady state after passing.
- The amended pre-registration lists the goal-8 sampling and branch keys it copied, but not this difference, so it's undisclosed.
- Fix: correct the comment, and add a note to the record that the stop rule differs from goal 8.
- Related, in FINDINGS: "once the passing branches held" and "ask 11 happened because b2 was still live" are both wrong. Asks 10–12 are one round, and every live branch is asked before the stop check runs.

2. FIX-BEFORE-PUBLISH: the corrected smoke-test text overclaims.
- It says the smoke test "provably PRECEDED the launch (its commit predates it)". The commit is stamped 19:24:24, the same second as the stated D launch.
- That D launch time is itself derived (log mtime minus the summed per-ask seconds), but unlike arm A's it isn't labelled as derived.
- cache_n=0 shows the smoke prompt didn't get into the cache. It says nothing about which came first.
- Fix: say "consistent with preceding; not resolvable at one-second precision", and label D's launch time as derived.

3. FIX-BEFORE-PUBLISH: the capability ranking survives in the E2 design log.
- FINDINGS:21–22 still reads "35B-MoE/GPU vs small-model/CPU … the capability contrast IS the experiment".
- That block was written before scoring, so don't edit it in place (see the process judgement below). Add a dated correction that points to it.

4. FIX-BEFORE-PUBLISH: the finding-4 marker says something false.
- opus_review_2026-12-19.md and the round-3 triage both say finding 4's text was "never recovered". It is in my round-1 output in this session's transcript, verbatim:

4. FIX-BEFORE-PUBLISH: the ladder doesn't use "the same bar (0.97)" across arms. (README.md:51, FINDINGS.md:24 "same ruler throughout (… bar 0.9700)")
- The goal.json files show arm A (rrlyrae-modes-dr4) and half of arm B (-warm, night 5) used AP_PASS 0.9500. Only climb, hint and fuse use 0.97.
- The bar changes the normalized SCORE fed back each round, and night 5's pass-freeze regime. FINDINGS itself calls night 5 confounded.
- Fix: say "same split, same labels; bar 0.95 (A, B-night5) / 0.97 (B-night6, C, D)". Count only night 6 as the clean arm-B measurement.

- The marker's other claim, that this was the ladder-bars item, is correct.
- Fix: restore this text in the review, and correct the triage line.

5. NICE-TO-HAVE: one self-overlap B−ref, two numbers.
- holdout_train4.txt has +0.0380 [+0.0035, +0.0743]; holdout_bothsides.txt has +0.0371 [+0.0008, +0.0776].
- They differ because the resamples differ: the newer script re-seeds 20261220 for each pair, while the older run shared one RNG stream across pairs.
- holdout_clean.md sends readers to holdout_train4.txt for the other pairs without noting this. Add one line on how each set of resamples was drawn.

6. NICE-TO-HAVE: commit f8fe344's message can't be corrected.
- It still says "P1–P4 all met … disclosure-vs-cold contrast significant across two models".
- Git history is immutable, so name that commit message in the corrections block.

7. Verified clean:
- Fix 1: every D−A, B−A and D−B figure in README and FINDINGS matches holdout_bothsides.txt, in both shapes. No sentence still presents D−A as the effect of the disclosure alone.
- Fix 2: I recomputed the prevalence-adjusted values: 0.94259 test and 0.96748 clean. FAILED is marked and the explanation is labelled post-hoc.
- Fix 3: I re-derived the census independently: train4 ∩ test3 = 623, and train4 ∩ train3 = 603.
- Fix 4: the retraction is present, both-shape tables are given, and README's "+0.037 to +0.069" matches the table.
- Fix 5: every derived raw checks out (0.9429, 0.9370, 0.9436, 0.9087, 0.9356, and ask 11 = 0.9176), and all are labelled as derived.
- Fix 6: the PENDING bullet is gone and arm A's launch time is labelled as derived.
- Fix 7: apart from finding 3, "larger/smaller", "survives everywhere" and "stalling" are gone, and "stall" is now limited to the 36 asks.
- Nice-to-haves:
  - the failure-class gap is disclosed;
  - both verifier comments are updated (apart from finding 1);
  - calibrate now prints "policy".
- The grader script is wired correctly:
  - the percentiles are indices 24 and 974;
  - both members of each pair are drawn from the same resample;
  - self-overlap is rank(H,H) and disjoint is rank(other,H);
  - the E2 historical shape is rank(train,test).
- The disjoint rows are labelled honestly. rank() never sees labels, so fitting on selection-exposed test-half curves leaks no label information. The artifact-level exposure is the same in both shapes, as the record says. Note that the self-overlap shape on 20261221 is the fit set B and D were tuned with. The reference artifact (ref) is the most shape-sensitive (0.908 vs 0.886), and that is most of why B−ref changes between the two shapes.
- The published round-3 review matches round3-notes.md. That file in turn matches my output, apart from formatting (box tables, lost bold) and the dropped title and OpenCode note. The triage summarises findings 1–9 accurately, except for the "never recovered" claim in finding 4.

Checklist

┌───────────────────────────┬──────────────────────────────────────────────────────────────────┐
│           Item            │                              Status                              │
├───────────────────────────┼──────────────────────────────────────────────────────────────────┤
│ Fix 1 (D−A decomposition) │ Landed                                                           │
├───────────────────────────┼──────────────────────────────────────────────────────────────────┤
│ Fix 2 (P4 direction)      │ Landed                                                           │
├───────────────────────────┼──────────────────────────────────────────────────────────────────┤
│ Fix 3 (exposure census)   │ Landed                                                           │
├───────────────────────────┼──────────────────────────────────────────────────────────────────┤
│ Fix 4 (call shapes)       │ Landed                                                           │
├───────────────────────────┼──────────────────────────────────────────────────────────────────┤
│ Fix 5 (derived raws)      │ Landed; stop-reason wording wrong (1)                            │
├───────────────────────────┼──────────────────────────────────────────────────────────────────┤
│ Fix 6 (launch gate)       │ Partial: smoke overclaim, D launch time not labelled derived (2) │
├───────────────────────────┼──────────────────────────────────────────────────────────────────┤
│ Fix 7 (wording)           │ Partial: design log still ranks the models (3)                   │
├───────────────────────────┼──────────────────────────────────────────────────────────────────┤
│ Nice-to-haves             │ Partial: comment regressed (1), finding-4 marker false (4)       │
├───────────────────────────┼──────────────────────────────────────────────────────────────────┤
│ New-error hunt            │ Findings 1, 2, 4 and 5                                           │
└───────────────────────────┴──────────────────────────────────────────────────────────────────┘

Process judgement (in-place annotations)

Both cases (a) and (b) are fine in spirit. The rule should be split by document type:
- Pre-score blocks (pre-registration, launch gate) and third-party reviews should be append-only. Their value is that they weren't changed after their timestamp.
- Results prose may be corrected in place, but only if the correction quotes the original sentence.

Case (b), holdout_clean.md: a results write-up. The corrections quote the original sentences, so they comply.

Case (a), the round-1 review: the bracketed author note shouldn't sit inside the reviewer's text. Put the recovered finding 4 back in place under a one-line provenance note, and move any commentary to the triage section.

Edits this round that broke the rule:
- the pre-score launch-gate block was rewritten in place, and the PENDING bullet was deleted, not quoted;
- the E2 verdict's original "much larger model" and "stalling" wording was deleted without being quoted.

Restore both as quoted originals inside correction blocks.

Verdict

Science: fix findings 1–4 first. All are text fixes; none needs a new run. The numbers are now right and reproducible, and what's left is wording and record-keeping.

loop-kit: unchanged; not re-audited.

---

## Author triage — round-4 remediation (2026-12-19)

Findings 1-4 applied, all pre-verified against sources before
editing: (1) stop rule corrected in both xmodel verify.py comments
AND a dated correction appended to the pre-score amendment disclosing
the undisclosed min_iterations difference (goal 8 = 40, E2 = 0 ->
time-to-first-pass, not post-pass steady state); the FINDINGS
timeline's causal claims ("passing branches held" / "b2 still live")
replaced - asks 10-12 are ONE round (b1 retired by the round-3 reseed
line), all live branches asked before the stop check, rebranch runs
before the break; (2) smoke claim downgraded to "consistent with
preceding, not resolvable at one-second precision", cache_n=0
re-scoped to cache-leak-only, D launch time labelled derived;
(3) dated retraction appended to the pre-score design-log bullet
(the block itself untouched, per the now-formalized append-only rule);
(4) recovered finding-4 text restored in the round-1 review under a
one-line provenance note (no author commentary inside the reviewer's
text), the false "never recovered" triage line corrected with the
original quoted, and FINDINGS item 9 extended: only night 6 counts
as the clean arm-B ladder measurement. Nice-to-haves 5-6 applied:
resample-provenance line in holdout_clean.md (shared RNG stream vs
per-pair re-seed, ~0.001-0.003 wobble); commit f8fe344's wrong
message named in the corrections block, not rewritten.

Process: the reviewer's type-stratified record-keeping rule adopted
as STARTER.md ground rule 7. Both rule violations the reviewer named
were repaired by RESTORING the deleted text as quoted originals
inside correction blocks (the PENDING name-gate bullet; the "much
larger model"/"stalling" wording) - quotes taken verbatim from
pre-remediation commits (5f515f2^, f8fe344), not from memory.

Pattern acknowledged: rounds 3 and 4 each caught errors introduced
by the PREVIOUS round's fixes (round 3's PENDING deletion, its
"provably preceded", its "matching goal 8" comment; round-5 note:
the "~0.943-0.945" arithmetic listed in the original triage text was
NOT a fix regression - it came from the original E2 results commit
34289ea and was a legitimate round-3 catch; the mislabel is mine). Every fix now gets quoted-original treatment and the
append-only rule is written down, so the reviewer's regression check
has a stable target.
