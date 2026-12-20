# External review — Claude Opus (2026-12-19)

Reviewer: Claude Opus, run by the author on the pinned bundle
(`/tmp/opencode/external_review/bundle.md`, 37 files, md5 manifest; protocol
in `review/EXTERNAL_REVIEW.md`). All 37 md5s verified by the reviewer;
loop-kit suite re-run (72/72 at the time); night-8 artifact re-graded by
the reviewer to exactly 0.974960; the reviewer independently wrote and
ran a sandbox escape, ran the quickstart against a stub engine, and
bootstrapped the AP numbers. Review reproduced below verbatim (pasted
by the author; findings 3-5 missing from the paste — recovered via the
bar-quote in the misquote table; the rest may be missing from the record).

Author response: every finding triaged; blockers fixed before
publication (remediation commits listed at the bottom).

Editorial note (round 2): the review text below was pasted by the author
and is lightly edited - findings 3 and 5, missing from the original
paste, are restored (full text supplied from the original output); the
author email quoted in finding 24 is redacted.

---

## Verdicts

- loop-kit: fix first (findings 1, 18, 19).
- Science: fix first (findings 2-17).

## Findings

1. BLOCKER: the sandbox has a one-line escape that the AST layer can't
see. (loop-kit/sandbox.py, loop-kit/README.md:46, Science/README.md:25)
   - Quoted: "Either layer alone seals imports"; "no network from the
     sandbox. Artifacts run sealed".
   - What the reviewer ran: an artifact that imports only allowed modules
     and uses random._os and typing.sys.modules["builtins"].
   - Result: check_imports returned [] and run_artifact reported ok.
     Inside the sandbox the artifact read /etc/hostname, listed $HOME,
     wrote a file outside the temp dir, imported socket, and could reach
     os.fork. With that access it can read mode_crossmatch.csv, rebuild
     the md5-seeded split, or rewrite verify.py or sandbox.py for later
     rounds.
   - Why it matters: not a "__subclasses__-style" exotic escape. Plain
     attribute access on allow-listed modules.
   - Fix: say the boundary honestly ("import policy only; no filesystem,
     network or process isolation; any allowed module leaks os/sys").
     For real isolation, run the child under a separate uid with
     unshare -n or bwrap and a read-only bind. Add a regression test for
     the random._os case. Drop "no network from the sandbox" from the
     Science README.

2. BLOCKER: the dates in FINDINGS are later than the commits that
contain them, which undermines the pre-registration claim.
   - FINDINGS.md:3,53,100,153,270,325,362 are all dated 2026-12-20.
   - Git: every Science commit falls between 2026-12-18 08:38 and
     2026-12-19 14:41. Goal 5's log says "(2026-12-20)" but was committed
     12-18 23:37. Night 8 says 12-20 but was committed 12-19 13:17.
   - Why it matters: an outsider who checks git log sees entries dated
     after they were written, which reads as backdating.

3. BLOCKER: "Eight nights" and "~6 h overnight runs" are false.
   (README.md:3,33)
   - Run logs and commits show eight runs of roughly 13-42 minutes
     each, over about 30 hours of wall clock.
   - Nights 6, 7 and 8 ran on 12-19 at about 09:21-10:01, 10:33-11:14
     and 11:46-12:28. Night 1's verdict was committed at 15:41.
   - Every goal.json sets wall_s: 7200. FINDINGS.md:189 says "6 h wall".
   - Fix: use "eight runs" or "eight sessions", give the real
     durations, and state that 6 h was a ceiling that was never
     reached.

4. FIX-BEFORE-PUBLISH: the ladder doesn't use "the same bar (0.97)" across arms. (README.md:51, FINDINGS.md:24 "same ruler throughout (… bar 0.9700)")
- The goal.json files show arm A (rrlyrae-modes-dr4) and half of arm B (-warm, night 5) used AP_PASS 0.9500. Only climb, hint and fuse use 0.97.
- The bar changes the normalized SCORE fed back each round, and night 5's pass-freeze regime. FINDINGS itself calls night 5 confounded.
- Fix: say "same split, same labels; bar 0.95 (A, B-night5) / 0.97 (B-night6, C, D)". Count only night 6 as the clean arm-B measurement.
[Provenance: restored verbatim from the reviewer's round-1 output, 2026-12-19.]

5. FIX-BEFORE-PUBLISH: there's no uncertainty on any AP, and several
claims are smaller than the noise.
   - Bootstrap result: 1000 resamples of the 1,239-curve test split
     give the night-8 best an SD of 0.0063 (95% CI 0.961-0.986).
   - Claims inside the noise: "+0.0001" (night 6), "stopping 0.0011
     under the author's own measurement" and "cannot be pushed past
     the height of the best mechanism" are 0.02-0.2 SD effects.
   - What holds up: the paired D-B gain has a 95% CI of [+0.0027,
     +0.0200], so the main ladder result is real.
   - Fix: report a bootstrap CI for every headline AP. Remove the
     "ceiling = recipe height - 0.0011" reading.

6. FIX-BEFORE-PUBLISH: everything is tuned and selected on the one split
it's graded on.
   - Each round's feedback is computed from hidden test labels: AP,
     top-50 purity, and per-class profile means. Best-of-42 is then
     reported on that same split.
   - The author chose the arm-D recipe and its 1:1 vs 2:1 weighting on
     the same test labels (scripts/ensemble_check.py uses
     verify.load_split() and y).
   - The 0.97 bar was set after seeing those ensemble numbers.
   - Fix: say this plainly in README. Ideally re-grade the finals on a
     fresh holdout, for example the DR4 stars outside the 2,478 pool or a
     new seed over a disjoint subset.

7. FIX-BEFORE-PUBLISH: "never saw any labels" and "held-out" are
overclaims. (FINDINGS.md:507; FINDINGS.md:425 "the champion saw no
labels")
   - The night-3 champion was selected by feedback computed on DR2
     labels of exactly the "held-out-split" half that the study grades.
   - It then served as goal 4's baseline on a new split that overlaps
     about half of those stars.
   - Fix: "never trained on labels, but selected by label-derived
     feedback on this half".

8. FIX-BEFORE-PUBLISH: "9 catalog labels rejected by both later
releases" overstates one of the nine. (README.md:42)
   - mode_corrections.csv row 5283378191529964160 is RRc→BOTH→BOTH. A
     two-mode solution contains the first overtone, so it doesn't reject
     RRc.
   - label_stability.py release_support() counts BOTH as siding with the
     champion in either direction.
   - Fix: "8 rejected + 1 reclassified as two-mode".

9. FIX-BEFORE-PUBLISH: the p-value isn't recorded anywhere and doesn't
test the claim it's attached to. (README.md:42 "p = 5.2e-8")
   - It isn't in FINDINGS or the summary. Reproduced by the reviewer as
     a hypergeometric sf(9; 2478, 17, 185) = 5.2186e-8, so the number is
     correct.
   - It only tests the boundary set against a random subset. Any decent
     classifier's disagreements with noisy labels are enriched for label
     errors, so it doesn't show the model "tracks the pipeline's own
     decision boundary" (FINDINGS.md:485).
   - Fix: record the test and its script. Add a null: the enrichment in
     the hand reference's disagreement set.

10. FIX-BEFORE-PUBLISH: "23/42 passes" mostly counts resubmissions of
the same file. (FINDINGS.md:9)
   - night8/best/meta.json says b2, i=3. best/rank.py is byte-identical
     (md5 e0e593…) to the final files of b2, b4, b5 and b7.
   - So the "winner (b7, passed ask 40)" is the ask-3 file, carried
     forward under pass-freeze ("Reply with the same whole file",
     persist.py:611).
   - Fix: report unique passing artifacts, and attribute the 0.97496
     file to b2 at ask 3.

11. FIX-BEFORE-PUBLISH: the model saw a contradictory disclosure in
arm D.
   - Persist sends objective as the system message (verified in
     night4/transcript.jsonl).
   - goals/rrlyrae-modes-dr4-fuse/goal.json still says "measured at
     0.9748". That is the recipe the pre-launch correction withdrew. The
     seed says 0.9761 at 1:1.
   - Fix: disclose this as a deviation in the verdict, and correct the
     objective for any rerun.

12. FIX-BEFORE-PUBLISH: the memorizer anchor scores 0 whether or not
the sandbox works. (scripts/calibrate_modes_dr4_fuse.py:42)
   - It does with os.open(...) as fh:, and os.open returns an int, which
     raises TypeError even unsandboxed.
   - The open() fixture only catches a leak because identity order
     happens to normalize to 0.0074 instead of 0.
   - Fix: leak fixtures should use the labels to return a perfect order,
     and expect 0.00 only because they're blocked. Add a random._os
     fixture.

13. FIX-BEFORE-PUBLISH: two pre-run claims were committed at or after
launch.
   - Goal 4's "Planned reads" were committed at 22:01:02. Night 4 had
     already started by about 21:59: its log ends 22:12:23 and the
     per-ask times alone add up to ≥802 s.
   - Goal 6's reads (commit f399dc8, 09:21:58, "launched") are at
     launch, give or take a minute.
   - Goals 7 and 8 are clean: committed at 10:28 and 11:39, about 5 and
     7 minutes before launch. No verdict commit edits an earlier
     pre-registration (checked with git show).
   - Fix: in README, call only goals 7 and 8 PRE-REGISTERED.

14. FIX-BEFORE-PUBLISH: the README's "pre-registered" conclusion was
written after the run. (README.md:61 "The program's conclusion,
pre-registered before arm D ran")
   - The pre-registration (FINDINGS.md:71-84) lists reads. The quoted
     conclusion ("cannot be pushed past the height…") is verdict text.
   - Fix: "The pre-registered BREAK read was met; the conclusion drawn
     from it:".

15. FIX-BEFORE-PUBLISH: reproduction depends on bytes nobody else can
get.
   - The split seed is XORed with md5(series.csv) (verify.py load_split).
     series.csv is a TAP query result that is gitignored.
   - Its md5 (bb393fde…) is only in data/gaia/MANIFEST, which is also
     gitignored, despite README.md:31,101. STARTER.md has only the HTRU2
     md5.
   - Any re-fetch that differs by one byte gives a different split, so
     every number shifts.
   - Fix: commit data/gaia/MANIFEST plus the exact ADQL. Better, commit
     the 2,478 test/train source_id lists.

16. FIX-BEFORE-PUBLISH: the step-5 reproduction instruction is false.
(README.md:105 "the exact persist.py invocation is at the top of each
results/nightN-run.log")
   - Line 1 of each log is goal: …. No flags (--url, --branches,
     --wall-s, --yield-poll-s) are recorded.
   - Fix: add the real command lines, or have persist log sys.argv.

17. FIX-BEFORE-PUBLISH: hardcoded personal paths make clones fail.
   - Every goals/*/goal.json has /home/eejohnso/Projects/Science/....
   - verify.py uses LOOP_KIT = os.path.expanduser("~/Projects/loop-kit").
   - 40+ tracked logs and transcripts contain /home/eejohnso.
   - Fix: use an env var or a path relative to __file__ for loop-kit,
     rewrite the goal.json paths, and document the required layout.

18. FIX-BEFORE-PUBLISH: references to unpublished or private material.
   - loop-kit: README.md:9, docs/design.md:5-6 and persist.py:26 cite
     llm-serve/bench-results/FINDINGS.md as "dated evidence".
   - Science STARTER.md: cites ~/Projects/csvstats/goals/csvstats/goal.json,
     llm-serve/scripts/bench-order-nightly.sh,
     /var/lib/docker/ik_llama.cpp/strata-cmp-iq3s/strata.log and
     /dev/shm/qwen-swap-hold-cpu.
   - Fix: remove these, or mark them "private, not published".

19. FIX-BEFORE-PUBLISH: loop-kit's docs contradict its own behaviour on
non-pass exits.
   - docs/design.md:61 says "runners should exit 0 with an outcome line".
   - persist.py:830 returns 1 on every non-pass. Confirmed with the
     quickstart: budget stop → rc=1.
   - Fix: change one or the other.

20. NICE-TO-HAVE: the arm-D verifier and calibrate script are
copy-pasted and stale.
   - goals/rrlyrae-modes-dr4-fuse/checks/verify.py:2 says "Verifier for
     the rrlyrae-modes-dr4-climb goal", and :32 points at the wrong
     calibrate script.
   - scripts/calibrate_modes_dr4_fuse.py:15 says "night-3 champion" but
     the code tests night6/best.

21. NICE-TO-HAVE: README contradicts FINDINGS on goal 2. (README.md:40
"ties its own cold ceiling")
   - FINDINGS:661-663 shows cold 0.544 → best 0.6745.
   - Fix: "climbs 0.54→0.674 raw, 0.0255 short of the bar".

22. NICE-TO-HAVE: README overstates where the full record lives, and
the model is unnamed.
   - README.md:13 "full record — … transcripts" conflicts with the
     bundle header, which calls transcripts excluded. They are tracked
     in git, so this is fine, but the review premise disagrees.
   - The model/quant is never named ("a local Qwen engine"). STARTER
     hints at strata-cmp-iq3s on ik_llama.cpp.
   - Fix: name the model, quant and engine version.

23. NICE-TO-HAVE: the quickstart scaffold passes on any reply
containing "TODO".
   - The quickstart works as written: scaffold succeeds, --goal/--url
     run, the stdlib-only imports are confirmed.
   - But the template verifier passes on any reply containing the string
     "TODO" (ok = "TODO" in text).
   - Fix: make the template fail closed.

24. NICE-TO-HAVE: publishing the history exposes a personal email. Git
history carries the author email [author email redacted] on every commit.
Rewrite it, or accept it knowingly. (Email redacted by the author in this copy.)

## Claim verification (axis 1)

Supported:

| Claim | Source |
|---|---|
| 0.9234 | FINDINGS:775 |
| 0.9227 / ask 10 | :533, :553 |
| 0.9008 | :553, :639 |
| 0.9372 | :368 |
| 0.9437 | :433 |
| 0.963625 / 0.963718 | :202, :278 |
| ask 5 | :277; log: night5 ask 5 PASS |
| ~84 asks | :217 |
| 0.97496 | :10; re-graded by reviewer: 0.974960 |
| 0.9761 | :95 |
| ask 3 | log: night8 ask 3 PASS |
| 23/42 | :9; log: 23 PASS lines (see finding 10) |
| 2,488 | summary |
| 0.5-0.7% | summary |
| 5.4% | :482; 10/185 |
| bars 0.93 / 0.92 / 0.95 / 0.97 | goal.json files |

Misquoted:
- "9 rejected" (finding 8)
- "same bar 0.97" (finding 4)
- "ties its own cold ceiling" (finding 21)

Not found:
- p = 5.2e-8: not in any file, but it reproduces (finding 9).
- "~350 asks": the run logs give 306 across the eight runs, plus smokes.

Only survives without transcripts: nothing. The reviewer checked the run
logs and archived artifacts directly.

## Other axes

- License: the two LICENSE files are identical (MIT, same holder). Clean.
- Secrets: no credential-like strings in the bundle or in tracked files.
  Clean.
- "Pinned at pin-ed6a63d": true. loop-kit HEAD differs only by LICENSE, and
  pin-ed6a63d predates night 1.

## Author triage - remediation commits (round 1, 2026-12-19)

- loop-kit: `pin-a2e6b51` (sandbox honesty wording + TestDocumentedBoundary
  regression test, private-project refs marked, exit-code doc fix,
  fail-closed scaffold template, argv logging).
- Science: `e725731` (corrections block, leak anchors + unsealed
  controls, committed split + MANIFEST, portable verifiers, README
  rebuilt, review published), `24a8602` (sessions-not-nights +
  bootstrap uncertainty program).

Round 2 audited these fixes; see
`results/reviews/opus_review_round2_2026-12-19.md`.
