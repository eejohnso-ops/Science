# External review round 5 — Claude Opus (2026-12-20): regression audit of the round-4 remediation

Reviewer: Claude Opus, fifth round, run by the author against the
pinned bundle (`/tmp/opencode/external_review/bundle5.md`, 9 files,
md5 manifest; protocol `review/EXTERNAL_REVIEW_ROUND5.md`). Notes
pasted by the author, unedited (markdown tables kept as received).
Reviewer verified all 9 md5s, re-ran the verifier (0.942266 for the
night-6 B artifact), and checked quote fidelity against git history.
Author remediation follows at the bottom.

---

Not ready to publish yet: findings 1 and 2 still need fixing. All 9 md5s match disk.

Findings

1. FIX-BEFORE-PUBLISH: the "verbatim" finding 4 in the round-1 review is only its title.
- opus_review_2026-12-19.md restores the heading line only. The three sub-bullets are missing:
  - the goal.json bars by arm;
  - the effect on the normalized score and pass-freeze;
  - the Fix line.
- Those bullets are in review/round4-notes.md and the published round-4 review.
- Both the provenance note and the round-4 triage say the text was restored "verbatim". It wasn't.
- The provenance note is also four lines, not the promised one line, and it includes author commentary ("The author's earlier placeholder … was false").
- Fix:
  - paste all four lines of finding 4 from the round-4 review;
  - cut the note to one line, e.g. "[Provenance: restored verbatim from the reviewer's round-1 output, 2026-12-19.]";
  - leave the "never recovered" correction in the round-3 triage, where it already is.

2. FIX-BEFORE-PUBLISH (new error): the corrected verifier comment overgeneralises.
- Both xmodel verify.py files now say "The dr4 goals (goal 8 incl.) set min_iterations=40". goals/rrlyrae-modes-dr4/goal.json (goal 4, arm A) has no min_iterations. Only warm, climb, hint and fuse set it to 40.
- Fix: "goals 5–8 (warm, climb, hint, fuse) set min_iterations=40".
- The same comment's "[Round 2's inherited comment…]" gives the wrong origin. The no-pass-feedback text was copied from dr4-climb (1b52ccd) when E2 was created (c6c5dd0), not in round 2. It was also correct for climb.
- These are comment-only edits; the verifier code is unchanged.

3. NICE-TO-HAVE: the round-4 triage mislabels where one error came from.
- Its "Pattern acknowledged" sentence lists the "~0.943–0.945" arithmetic among errors introduced by the previous round's fixes.
- That text is from the original E2 results (34289ea), caught in round 3. It was never introduced by a fix.

4. NICE-TO-HAVE: "already in flight" is inaccurate.
- The arm-D timeline says asks 11 and 12 "were already in flight" when ask 10 passed. With parallel 1 the asks run one after another, so neither had started.
- Fix: "were still to be asked in that round".
- The rest of the causal account checks out against persist.py:687–691 and the D log:
  - round 4 asked b0, b2 and b3;
  - b1 was retired by the reseed after ask 9;
  - the rebranch (b2 retired, b4 forked, never asked) runs before the stop check;
  - nothing was asked after a pass, so "freeze nudge never fired into a scored ask" holds.

5. NICE-TO-HAVE: rule 7 doesn't cover restoration.
- Rule 7 makes review bodies append-only, but restoring finding 4 inserted text in the middle of one.
- That restoration is the right call. The rule just needs a clause such as "restoring verbatim reviewer text, with a provenance line, is permitted".

6. NICE-TO-HAVE: two quotes differ from the source in their quote marks.
- The restored PENDING bullet uses \". It renders correctly as Markdown but not as raw text.
- The timeline quote changes "verifier passed" to 'verifier passed'.
- Either use different outer quote marks, or note "inner quotes normalized".

Verified clean

- Quote fidelity:
  - the PENDING bullet matches 5f515f2^ lines 188–190, apart from the quote marks;
  - "reproduces on a second, much larger model (35B-total/~3B-active MoE, GPU)" and "cold search stalling far below the bar" match f8fe344 lines 149–150;
  - the round-3 timeline and "provably PRECEDED" quotes match a4e1ff9.
- Fix 1 (stop rule): the amendment's correction is accurate. Goal 8 has 40, E2 has the default 0, so arm D measured time to first pass. The quoted-original treatment is correct.
- Fix 2 (smoke test): "consistent with preceding… not resolvable at one-second precision" is in place. cache_n=0 is limited to ruling out a cache leak, and D's launch time is labelled derived. No "provably" remains outside quoted text.
- Fix 3 (design log): the diff only adds lines. The dated retraction bullet sits after the family-caveat sentence, and no original line changed.
- Nice-to-haves 5–6: the resample-provenance line is accurate (+0.0380 vs +0.0371 as reported). The f8fe344 message is named in the record, not rewritten. Corrections item 9 now says only night 6 counts as the clean arm-B measurement.
- Regression:
  - STARTER rule 7 only adds text; rules 1–6 are unchanged.
  - Both verify.py diffs change comments only. Re-running the verifier on the night-6 B artifact gives raw AP 0.942266.
  - round4-notes.md matches my round-4 output, apart from Markdown formatting.
  - The published round-4 review is those notes plus a header and the triage.

Verdict

Science is not clean yet. It needs findings 1 and 2: four lines pasted into the round-1 review, and a one-line fix to both verifier comments. Both are text-only, and no numbers are affected. Once they're in, I see no remaining blocker. Publishing (the history rewrite and creating the GitHub repo) is your call; I haven't done any of it.

---

## Author triage — round-5 remediation (2026-12-20)

Findings 1-2 (fix-before-publish) applied: (1) round-1 review now
carries finding 4 COMPLETE - title plus all three sub-bullets
(goal.json bars by arm; normalized-score/pass-freeze effect; the
Fix line) - copied verbatim from the published round-4 review, with
the provenance note cut to one line and no author commentary inline
(the "never recovered" correction already lives in the round-3
triage, left in place); (2) both verifier comments de-generalized
per the goal.json census - goals 5-8 (warm, climb, hint, fuse) set
min_iterations=40; goals 1-4 including dr4 arm A do not - and the
origin claim corrected: the no-pass-feedback text was copied from
dr4-climb (1b52ccd) at E2 creation (c6c5dd0), was TRUE for climb,
and round 2 never introduced it (facts verified against
`git show 1b52ccd:.../verify.py`, `git show c6c5dd0:...` and the
goal.json census before editing).

Nice-to-haves 3-6 applied: round-4 triage's "Pattern acknowledged"
corrected (the "~0.943-0.945" was an original-results error caught
in round 3, not a fix regression); "already in flight" -> "still to
be asked in that round (parallel 1: serial asks)"; rule 7 gained the
restoration exception (complete restored text + one-line provenance,
commentary only in triage); quote marks fixed - the PENDING bullet
is now a blockquote with raw inner quotes, and the timeline quote
carries an explicit "inner double quotes normalized" annotation.

With findings 1-2 in, the record matches round 5's "no remaining
blocker" condition; publication remains gated on the author's
explicit go.
