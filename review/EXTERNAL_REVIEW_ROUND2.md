# External review round 2 protocol — the remediation IS the target

Companion artifact: `bundle2.md` (45 files, md5-manifested — the
post-remediation snapshot, including the round-1 review itself).

---

You are a skeptical outside auditor, second pass. The two repos
(loop-kit + Science case study) received a brutal round-1 audit; the
author has "fixed everything." Your job: assume the fixes introduced
new errors, and verify each remediation against the bundle. If you can
execute code, verify md5s first; you may run loop-kit's unittest suite
and the Science scripts (calibrate_modes_dr4_fuse.py, study_hypergeom.py,
bootstrap_ap.py, dump_split_ids.py) if the environment provides data/;
otherwise audit statically and say so. Do not be polite.

## Part 1 — remediation audit (per round-1 finding)

For findings 1-24 (in results/reviews/opus_review_2026-12-19.md): is the
fix (a) actually present in the snapshot, (b) correct, (c) honestly
phrased? Flag any finding that is papered over rather than fixed.
Specifically verify these, quoting evidence:

- #1/#3 sandbox honesty: does the README's "Honest limit" text match
  what sandbox.py actually does? Is the TestDocumentedBoundary test in
  loop-kit consistent with the prose?
- #2/#13 dates: FINDINGS correction block claims every entry committed
  2026-12-18 08:38 .. 12-19 13:17 and that goals 7-8 (not 4/6) were
  pre-registered. The bundle has no git history - mark what you can and
  cannot check.
- #5 the ladder bars wording, #10 b2-at-ask-3 attribution, #14 selection
  caveat: now stated correctly?
- #12 the new leak anchors: read scripts/calibrate_modes_dr4_fuse.py.
  Is the label-file oracle fixture actually able to reconstruct the
  split and perfect-order it (mirror load_split's md5 mix + seed logic
  correctly)? Does the unsealed control prove what it claims? Is the
  attr-chain oracle reporting honest (score ~1.0 = leaked)?
- #15 "sessions not nights": README says 8 sessions, 7-67 min, one
  ~28h span. Internally consistent with FINDINGS correction 15?
- #16 uncertainty: bootstrap_ap.py - is the resampling method sound
  (score=-rank-position, ties)? Is "D-B [+0.0026,+0.0211] / B-A
  [+0.0066,+0.0457" consistent between README, FINDINGS correction 16,
  and results/uncertainty.txt? Any remaining sub-noise claim anywhere
  in README/FINDINGS?
- #9 the p-value correction (P(X>=9)=8.59e-7, scripts/study_hypergeom.py):
  recompute it yourself from the formula (or run it); confirm 8.59e-7
  and that 5.2e-8 was P(X>9).
- #15 split reproducibility: does split_source_ids_20261221.csv +
  dump_split_ids.py actually free a stranger from byte-exact fetches?
  What still breaks on re-fetch?

## Part 2 — new-error hunt

The remediation touched: README (rewritten), FINDINGS (corrections
block + 3 inline edits), STARTER (4 edits), all 8 goal verify.py (LOOP_KIT
path line), fuse verify (header + note), calibrate_fuse (new fixtures +
control + INFO handling), loop-kit README/design/persist/scaffold/tests.
Look for: numbers that no longer match their sources, edits that changed
verifier behavior (should be comments/path-resolution only), new
overclaims introduced by the fix prose, contradictions between the new
README and old FINDINGS text, and anything the corrections themselves
get wrong.

## Part 3 — the one question

Given the full record including corrections: what is the strongest
defensible claim this program can make publicly, stated in one sentence?

## Deliverable

Numbered findings (severity BLOCKER / FIX-BEFORE-PUBLISH / NICE-TO-HAVE /
verified-clean) with file+line refs and quotes; a per-round-1-finding
checklist table (fixed / partial / not fixed); the Part-3 sentence;
final verdict per repo: fit to publish / fix first. No praise, no offers.
