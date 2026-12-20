# External review round 5 — regression audit of the round-4 remediation

Target: ONLY the round-4 remediation diff (`835cd91..917edde`, 9
files). Pinned bundle: `/tmp/opencode/external_review/bundle5.md`
(9 files, md5 manifest, Science HEAD in header). loop-kit unchanged
(`pin-9476391`). The date rolled to 2026-12-20 during remediation;
corrected blocks stay dated 2026-12-19 (the day the work happened).

Pattern on record: rounds 3 AND 4 each found errors introduced by
the previous round's fixes. Assume round 4's remediation contains
new errors; find them.

## 1. Quoted-original fidelity (the round-4 promise: quotes from git, not memory)

- The restored PENDING name-gate bullet in FINDINGS must match
  `git show 1939d85^:results/FINDINGS.md` verbatim (note: the file's
  quote carries escaped `\\"` for the inner quotes - judge whether
  the rendering is faithful).
- The restored "much larger model" / "cold search stalling far
  below the bar" fragments must match
  `git show be63139:results/FINDINGS.md` verbatim.
- The recovered round-1 finding 4 restored in the round-1 review
  must match the round-4 review text (finding 4 in
  `results/reviews/opus_review_round4_2026-12-19.md`).

## 2. Fix-by-fix landing check (round-4 findings 1-4 + nice-to-haves 5-6)

1. **Stop rule.** Both xmodel verify.py comments: no "matching goal
   8" claim; state min_iterations default 0 vs goal-8's 40,
   time-to-first-pass. FINDINGS amendment block carries the dated
   stop-rule correction; the arm-D timeline's original wrong text
   is quoted inside its correction; claims re-checkable against
   persist.py 687-691 + the D run log (line 13 reseed before round
   4; asks 10-12 one round; "branch: retired b2, forked b3 -> b4"
   line 17 runs before the stop break). Verify the corrected
   timeline introduces no new factual error (branch lifecycle:
   b0/b1/b2 rounds 1-3; b1 retired end round 3, b3 seeded fresh;
   round 4 = b0,b2,b3; rebranch retires b2, forks b4 - never asked).
2. **Smoke.** "consistent with preceding... not resolvable at
   one-second precision"; cache_n=0 re-scoped to cache-leak-only;
   D launch labelled DERIVED. Any residual "provably" anywhere?
3. **Design log.** The pre-score model-substitution block untouched
   except an APPENDED correction bullet after the family-caveat
   sentence (check `git diff 835cd91..917edde -- results/FINDINGS.md`
   hunk placement).
4. **Round-1 review.** Finding 4 restored in place with ONLY a
   one-line provenance bracket (no commentary); the false
   "never recovered" claims corrected in round-3 triage (original
   quoted) - and NOT elsewhere rewritten.
5. **holdout_clean.md** resample-provenance line; **FINDINGS** the
   be63139 naming block; **STARTER.md rule 7** readable and
   consistent with what the round-4 remediation actually did.

## 3. Self-audit to extend (catch our own slop)

- Did any round-4 correction introduce an overclaim ("ROUND-4
  correction" blocks are long - do they assert anything the sources
  don't support)?
- The timeline correction says the freeze nudge "never fired into a
  scored ask". Check against the D log: any PASS followed by a
  same-branch ask? (b0 PASS ask 10, next b0 ask would be round 5 -
  never happened. b3 PASS ask 12 - last ask.)
- Check the round-4 triage section for claims about what was done
  that the diff doesn't actually show.

## 4. Regression spot-checks (3)

- Rule 7 in STARTER.md did not disturb rules 1-6 (diff check).
- verify.py edits are comments only: `git diff 835cd91..917edde --
  goals/rrlyrae-xmodel-d/checks/verify.py` shows no code-line
  changes; verifier still grades 0.942266 for the B artifact if you
  re-run it (unchanged data).
- Published round-4 review == review/round4-notes.md verbatim
  (header + triage appended only).

## Verdict format

FIX-BEFORE-PUBLISH / NICE-TO-HAVE / verified-clean list. If all
clean: say so plainly - publication (noreply history rewrite +
GitHub creation, eejohnso-ops) proceeds only on the author's
explicit go afterward.
