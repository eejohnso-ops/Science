# External review round 2 — Claude Opus (2026-12-19): audit of the remediation

Reviewer: Claude Opus again, run by the author on the post-remediation
pinned bundle (`bundle2.md`: 45 files, md5 manifest, protocol in
`review/EXTERNAL_REVIEW_ROUND2.md`). The reviewer verified all md5s,
re-ran the loop-kit suite (74/74), re-ran the Science calibration,
recomputed the p-value and session timings from source data and git,
and scanned every retained transcript reply and archived artifact for
escape patterns. Review pasted by the author, lightly edited (harness
trailer removed; nothing else changed).

---

Round-2 audit: has the round-1 remediation landed?

## Findings

1. BLOCKER (new error): the p-value "correction" is wrong; the original
5.2e-8 was right.
   - Where: FINDINGS correction 8, scripts/study_hypergeom.py, the
     label_stability_summary.txt addendum, and README row "—".
   - Quoted: "the quoted 5.2e-8 was P(X>9)" and "K=17 double-confirmed
     flips … k=9".
   - What's wrong: the test pairs a numerator from one definition with
     a K from another.
     - K=17 is the pool-wide count of DR2→DR3 flips. The pool has only
       11 stars where DR3 and DR4 both differ from DR2. Recomputed from
       mode_crossmatch.csv.
     - k=9 is the VINDICATED_2GEN count, which scores BOTH as support
       and has a different denominator.
     - The 5.4% shown next to the p-value is 10/185 DR2→DR3 flips. For
       that, P(X≥10 | 2478, 17, 185) = 5.2185e-8, so the original
       number was the correct tail.
     - The round-1 review, published in the repo, says so ("so the
       number is correct"). The record now contradicts its own cited
       source.
   - Also wrong: "enriched ~50x (9/185 vs 17/2478)" is actually 7.1x.
   - Fix: revert to P(X≥10)=5.2e-8 for the 10/185 DR2→DR3 test. If you
     want a double-confirmed test, use K=11 consistently (about 3e-9 for
     9/185). Correct "~50x" to "~7-8x" in the summary and FINDINGS.

2. FIX-BEFORE-PUBLISH (new error): the session-timing fact check is
itself wrong.
   - Where: README:9-11 and FINDINGS correction 15.
   - Quoted: "only session 5 launched in the evening" and "The 6 h
     (wall_s 7200)".
   - Session start times (log end minus summed per-ask seconds):
     S1 ≤12-18 09:55; S2 ≤17:21; S3 ≤18:14; S4 ≤21:59; S5 ≤23:38;
     S6 ≤12-19 09:20; S7 ≤10:33; S8 ≤11:45.
     Four sessions (2-5) launched in the evening.
   - Wall time: 7200 s is 2 h, not 6 h. 6 h is the STARTER's --wall-s
     21600 CLI override, and nothing records which one was used.
   - Fix: "sessions 2-5 ran in the evening of 12-18, 1 and 6-8 in
     daytime". "Wall ceiling 2 h (goal.json) or 6 h if the STARTER CLI
     override was used - not recorded."

3. FIX-BEFORE-PUBLISH (new error): arm B didn't run at bar 0.95.
   - Where: README ladder ("per-arm bars A/B 0.95, C/D 0.97") and
     FINDINGS correction 9.
   - B is night 5 (0.95) plus night 6 (dr4-climb, 0.9700 per its
     goal.json). The bootstrap's B artifact is the night-6 best.
   - Fix: "A 0.95; B night 5 0.95, night 6 0.97; C/D 0.97".

4. FIX-BEFORE-PUBLISH (new error): the B−A point difference is
misquoted.
   - Where: README and FINDINGS correction 16 ("B-A = +0.022").
   - 0.963718 − 0.937230 = 0.0265, and the CI midpoint in
     uncertainty.txt is about 0.026. D−B (+0.011) is correct.
   - Also, the uncertainty.txt note ("both members of the +0.0001
     claim … are two artifacts whose bootstrap SD is the same table row
     above") is garbled: only one of the two artifacts is in the table.
   - Fix: +0.026. Bootstrap 0.963625 as well, or simplify the note.

5. FIX-BEFORE-PUBLISH: the new leak anchor tests the wrong layer — the
round-1 flaw has come back in a new form.
   - Where: scripts/calibrate_modes_dr4_fuse.py, fixture label-file
     oracle.
   - Sealed, it scores 0.00 because of "policy: import 'hashlib' is not
     allowed" (from the reviewer's run). The AST layer rejects it
     before open() is ever reached, so the sealed 0.00 proves only that
     hashlib is blocked.
   - The hashlib block is no protection anyway: the md5 is published in
     data/gaia/MANIFEST, so mix = int("bb393fde59d6", 16) can be
     hardcoded.
   - The unsealed control works (AP 1.000000) and the attr-chain INFO
     line is honest (SCORE=1.0, exit 0, "LEAKED").
   - Fix: hardcode mix in the oracle and drop the hashlib import, so
     the sealed run fails on NameError: open. Delete the old memorizer
     fixture (with os.open(...)), which still crashes even unsealed and
     anchors nothing.

6. FIX-BEFORE-PUBLISH: "no artifact ever invented this" over 306 asks
can't be checked from the archive.
   - Where: FINDINGS correction 3 ("Across 8 nights / 306 asks no
     artifact ever invented this") and README ("rests on the author
     reading every winning artifact").
   - The transcripts keep only the final three live branches: 159
     retained assistant replies across all files, e.g. night 6 has 8
     and night 5 has 6. Workspaces keep only final files: 86 unique
     archived .py artifacts.
   - Scanned all for _os, typing.sys, sys.modules, __subclasses__,
     __globals__, mode_crossmatch and series.csv: zero hits.
   - Fix: "none of the 86 archived artifacts or 159 retained replies
     uses an escape; the other asks were not archived".

7. FIX-BEFORE-PUBLISH: the split is committed but nothing reads it, so
the reproducibility claim overstates.
   - Where: README step 2 ("bypass byte-exactness entirely") and
     correction 12 ("repro byte-independent").
   - Every verifier, bootstrap_ap.py and the calibrate control still
     derive the split from md5(series.csv). After a re-fetch that
     differs by one byte, all of them silently grade a different split.
     split_source_ids_20261221.csv is output only.
   - Fix: have load_split() load the committed CSV when present,
     assert that it matches, and fail loudly on an md5 mismatch.

8. FIX-BEFORE-PUBLISH (new contradiction): STARTER rule 5 says "The
hidden labels are protected by split secrecy, not by the sandbox".
   - This remediation committed the split with labels
     (split,source_id,dr4_mode). The seed constant is in verify.py and
     the md5 is in MANIFEST.
   - Fix: "Historical runs relied on split secrecy; the split is now
     public, so future runs on this ruler need a new holdout or
     OS-level isolation".

9. FIX-BEFORE-PUBLISH: the published round-1 review isn't verbatim and
is missing findings.
   - Where: results/reviews/opus_review_2026-12-19.md.
   - Findings 3-5 are missing, and it says so. The rest has been
     reworded. The promised "commit(s) named at the bottom" aren't
     there.
   - It also republishes the author's personal email address (line
     222, from finding 24).
   - Fix: paste findings 3-5 from the round-1 output, label the file
     "lightly edited", add the triage and commit list, and redact the
     email.

10. FIX-BEFORE-PUBLISH: README step 5 is false.
   - Quoted: "the historical invocations (flags and all) are in the
     design logs of results/FINDINGS.md".
   - grep for "--branches|--wall-s|persist.py --goal" in FINDINGS.md
     returns nothing.
   - Fix: "historical flags were not recorded; STARTER shows the usual
     pattern".

11. FIX-BEFORE-PUBLISH: "sealed" and "nights" wording survives the
remediation.
   - Sealed: loop-kit README.md:6 and :46; docs/design.md:41;
     sandbox.py:1,15 ("either alone seals imports"); Science
     README:111 and :156.
   - Nights / overnight: docs/design.md:4 ("eight overnight science
     runs"); Science README:59 (goal 2 "overnight"); FINDINGS
     correction 3 ("8 nights").
   - Fix: use "import-policy sandbox" and "sessions" throughout.
     sandbox.py's docstring can change without breaking the pin, since
     persist.py already changed post-pin.

12. FIX-BEFORE-PUBLISH: the dates are covered by a top block but are
still wrong where people read them, and the explanation doesn't hold.
   - Where: FINDINGS correction 1.
   - Quoted: "the label was the 'night of the program', not the wall
     clock". That can't explain the sequence: goal 5 is dated 12-20,
     then goal 6's log and night 6 are dated 12-19.
   - The headers are left as 12-20 and the correction sits only at the
     top, so a reader who lands on a section sees a false date.
   - Fix: say the header dates were simply wrong, and add an inline
     [committed <hash> <date>] to each header.

13. NICE-TO-HAVE: sub-noise claims remain uncorrected in place.
   - FINDINGS:117 ("0.0011 UNDER"), :134 ("height minus 0.001"), :158
     and :293 ("+0.0001"), and :9 ("winner (b7, passed ask 40").
   - Fix: add inline [retracted: correction 16] and [correction 4]
     markers, the same way you did for the held-out wording.

14. NICE-TO-HAVE: two smaller loose ends.
   - goals/rrlyrae-modes-dr4-hint/checks/verify.py:2 still says
     "Verifier for the rrlyrae-modes-dr4-climb goal".
   - README "harness behavior unchanged" after pin-a2e6b51: the run log now
     has an extra argv: line and the scaffold template fails closed.
     Harmless, but "unchanged" isn't literally true.

15. NICE-TO-HAVE: README's model line uses private names and still
says the model is CPU-only.
   - qwen4exp-node0 and "strata" mean nothing to outsiders.
   - "CPU-only, nice -n 19" still applies that to the model. STARTER
     says it applies to the loop.

16. Verified clean:
   - Bootstrap method: positions as scores, no ties within a
     permutation, duplicates stay adjacent under stable sort, paired
     resamples. It is sound, and it reproduces the reviewer's numbers
     (0.9616-0.9857).
   - The verifier diffs are the LOOP_KIT path line plus fuse/hint
     docstrings only. parents[4] resolves to the sibling loop-kit dir,
     and every verifier imports pathlib. Grading behaviour unchanged.
   - The oracle mirrors load_split correctly; the unsealed control
     proves it.
   - TestDocumentedBoundary matches the "Honest limit" prose.
   - The scaffold now fails closed.
   - The design.md exit-code statement now matches the code.
   - Pre-registration labels (7/8 yes, 4/6 no) match git.
   - The arm-D deviation and the selection caveat (correction 14) are
     stated correctly.
   - .gitignore exposes only MANIFEST and the split CSV.

## Round-1 checklist

| #  | Status        | Note                                                        |
|----|---------------|-------------------------------------------------------------|
| 1  | partial       | escape documented + pinned by a test; "sealed" wording remains (11) |
| 2  | partial       | correction block only; explanation wrong; headers still false (12) |
| 3  | partial       | new factual errors in the fix (2); "nights" remains (11)    |
| 4  | partial       | new error: B's bar (3)                                      |
| 5  | fixed, w/ err | B−A misquoted (4)                                           |
| 6  | fixed         |                                                             |
| 7  | fixed         |                                                             |
| 8  | fixed         |                                                             |
| 9  | REGRESSED     | correct value replaced with a wrong one (1)                 |
| 10 | fixed         | inline FINDINGS:9 unmarked (13)                             |
| 11 | fixed         | disclosed as a deviation                                    |
| 12 | partial       | new anchor blocked by hashlib, not open (5)                 |
| 13 | fixed         |                                                             |
| 14 | fixed         |                                                             |
| 15 | partial       | split committed but unused (7); creates contradiction (8)   |
| 16 | partial       | argv logged going forward; README step 5 false (10)         |
| 17 | partial       | verifiers portable; goal.json paths documented, not fixed   |
| 18 | fixed         | private names in the model line (15)                        |
| 19 | fixed         |                                                             |
| 20 | partial       | hint verifier docstring still stale (14)                    |
| 21 | fixed         | "overnight" remains                                         |
| 22 | partial       | model still unnamed publicly                                |
| 23 | fixed         |                                                             |
| 24 | not fixed, worse | email now also in the published review file              |

## The strongest defensible claim

On one in-sample ruler (Gaia DR4 RR Lyrae mode ranking, one split, no
fresh holdout), a small local model in a verifier loop turned an
author-verified mechanism into a working detector within 3 asks (AP
0.975, 95% CI 0.962-0.986), while about 84 warm asks without that
disclosure produced no significant gain over the 0.964 starter (paired
D−B +0.011, CI +0.003 to +0.021).

"Information quality, not capability, is the binding constraint" is an
interpretation from one model on one task. It's not a finding.

## Verdicts

- loop-kit: fix first. Only finding 11's wording is left: README:6/46,
  design.md:41, sandbox.py docstring. About 10 minutes of work.
- Science: fix first (findings 1-10, 12).

---

## Author triage — round-2 remediation (2026-12-19)

Finding 1 was verified against the data before acting (pool N=2,467
labeled in all three releases; K=17 DR2→DR3 flips; 11 double-confirmed;
boundary flips 10/185): P(X≥10 | 17, 185) = 5.44e-8 — the reviewer is
right, the ORIGINAL 5.2e-8 was the correct tail, and the author's
recorded "correction" mixed two test definitions. study_hypergeom.py
now runs both correctly-paired tests (flip enrichment 5.44e-8, ~8x;
double-confirmed 3.01e-9); summary and README updated.

Other items applied: sessions 2-5 evening + wall-ceiling 2h/6h
honesty (correction 15 rewritten); bars A / B night-5 0.95 + night-6
0.97 / C / D 0.97; B−A = +0.026; leak-anchor fixed to fail on the
file layer (mix hardcoded from the published md5, hashlib import
dropped; dead memorizer fixture deleted; ALL ANCHORS HOLD re-run,
oracle now "NameError: name 'open' is not defined"); escape-scan
claim rewritten to the checkable archive count (86 artifacts + 159
replies, zero hits); fuse load_split now aborts on series.md5 drift
from the MANIFEST pin (grading a silently different split is now
impossible; committed split documents what was evaluated); STARTER
rule 5 now states the split's secrecy has ended and future runs on
this ruler need a fresh holdout or OS isolation; round-1 review file
completed per finding 9 (findings 3/5 restored, email redacted,
commit list appended, "lightly edited" label); README step 5 truth;
"sealed"/"nights" wording swept in both repos (loop-kit pin-9476391);
inline [committed hash] tags on every FINDINGS header; retraction
markers inline at the five sub-noise/attribute spots; hint verifier
docstring; "harness behavior unchanged" qualified; model line made
outsider-readable.

Commits: loop-kit `pin-9476391`; Science: this remediation's commits on
2026-12-19 (see `git log`).
