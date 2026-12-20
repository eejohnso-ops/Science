# External review round 4 — regression + new-error hunt on the round-3 remediation

Target: ONLY the remediation surface (11 changed files since round-3
protocol commit `6c0784f`, plus 2 cross-reference files). Pinned
bundle: `/tmp/opencode/external_review/bundle4.md` (13 files, md5
manifest, Science HEAD in header). loop-kit unchanged (`pin-9476391`).

Round 3's findings were 7 fix-before-publish + 3 nice-to-haves.
Your job: confirm each landed as claimed, then hunt for NEW errors
introduced by the remediation itself (our pattern: every round's
fixes contain their own mistakes).

## Fix-by-fix verification checklist

1. **Fix 1 (D−A decomposition).** README + FINDINGS E2 verdict now
   say "starter PLUS disclosure vs cold", with B−A and D−B beside
   D−A in both shapes. Check every number against
   `results/holdout_bothsides.txt` (re-run `scripts/holdout_bothsides.py`
   yourself; the committed .txt must match). Check NO sentence
   anywhere still presents D−A as the disclosure effect alone.
2. **Fix 2 (P4 direction).** FINDINGS: P4's directional clause
   marked FAILED, prevalence-adjusted numbers (test (0.9569−0.2494)/
   (1−0.2494)=0.9426; clean (0.9764−0.2728)/(1−0.2728)=0.9675) —
   recompute; the subset-control account labeled post-hoc.
3. **Fix 3 (exposure census).** holdout_clean.md: 623/1239=50.3%
   replaces the inverted ≤1%; consequences as stated (pair cancels,
   only E1's 603 lineage-clean) — re-derive the census from the
   split code, don't trust the .txt.
4. **Fix 4 (call shapes).** Retraction sentence in holdout_clean.md;
   both-shape tables in holdout_clean.md + FINDINGS; the E1b B−ref
   row now +0.037 self / +0.069 disjoint. Cross-check the README's
   "+0.037 to +0.069 depending on fit shape" phrasing against the
   table (README no longer quotes the old +0.038 point value).
5. **Fix 5 (derived ask raws).** FINDINGS arm-D timeline: ask 1
   0.9429; asks 2-11 values 0.9370/0.9436/0.9087/0.9356 pattern —
   recompute all from the run-log normalized scores via
   raw = 0.2494 + s·0.7026; every derived figure labeled derived.
6. **Fix 6 (launch gate).** No stale PENDING name-gate line; smoke
   window corrected (no wall-clock claim, commit-order + cache_n=0
   argument); arm-A launch labeled derived time.
7. **Fix 7 (wording).** No capability ranking anywhere ("larger/
   smaller model" absent); "stall" bounded to the 36-ask window
   with the ask-36-improving caveat; "survives everywhere" gone.
8. **Nice-to-haves:** failure-class gap disclosed (arm A 5 zero
   asks, pruned branches); verifier comments de-climbed (both
   xmodel verify.py); calibrate "seal" → "policy"; round-1 review
   finding-4 gap marked.

## Deliberate process question (judge us)

Ground rule says corrections are ADDED AS BLOCKS, historical text
never silently rewritten. Two of our round-3 edits annotate
already-published text IN PLACE with bracketed notes:
(a) the finding-4 marker inserted into round-1 review file
`results/reviews/opus_review_2026-12-19.md`; (b) the "Round-3
correction:" sentences spliced into holdout_clean.md paragraphs.
Visible, labeled, original claims quoted inside the correction —
but not appended blocks. Rule-compliant in spirit, or should
published review files be edit-immune (corrections only appended)?

## New-error hunt

- Any number in the changed files that contradicts
  holdout_bothsides.txt or the run logs.
- Anywhere the triage block at the bottom of the published round-3
  review mischaracterizes a finding of the review above it.
- The published round-3 review vs `review/round3-notes.md`: must be
  verbatim (header + triage appended only).
- holdout_bothsides.py itself: bootstrap percentile indices
  (int(0.025·999), int(0.975·999)), pairings, prevalence math,
  disjoint/self shapes wired right; also whether the E1b "clean
  disjoint" shape (fit=test half) has any leakage subtlety we
  missed (B/D were selected ON the test half, so disjoint-fit
  grades are selection-exposed fits graded on clean labels — is the
  record's labeling of these rows honest about that?).

## What NOT to assume

- Reproduction needs the repo's data (TAP-derived series.csv +
  split CSVs pinned in data/gaia/MANIFEST); bundle alone cannot
  recompute scores.
