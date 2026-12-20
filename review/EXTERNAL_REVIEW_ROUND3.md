# External review round 3 — protocol

Target: the evidence layer added after round 2 — clean-holdout
transfer tests (E1/E1b/E1c) and the cross-model replication (E2) —
plus regression checks that round-2 remediations survived.

Pinned bundle: `/tmp/opencode/external_review/bundle3.md` (36 files,
md5-manifested; Science HEAD recorded in the header). loop-kit is
unchanged since your round-2 wording commit (`pin-9476391`).

## What to verify

1. **E1b's central definitional claim** (results/holdout_clean.md):
   that the full train half of split 20261221 is clean *for the
   session 4-8 artifacts* (arm B, arm D) — i.e. those 1,239 DR4 labels
   entered zero verifier feedback that selected B or D. Check against
   the verifiers' feedback channels (bundle contains fuse/hint/xmodel
   verify.py: what exactly do they feed back? test-half labels,
   class profiles from test stars only?). The ≤1% ancestor-exposure
   caveat (champion lineage through DR2 labels) — is it bounded right?
2. **The triangulated D−B numbers**: reproduce E1 (n=603, +0.003),
   E1b (n=1239, +0.0056), E1c fresh-split (+0.0143 with the 50%
   re-exposure caveat). scripts/clean_holdout.py is the pattern;
   holdout_train4.txt includes the paired table and the test-half
   B−ref row (+0.0519). Flag any pairing/CI that mixes split
   generations or misuses the normalization (score =
   (AP−prevalence)/(bar−prevalence)).
3. **E2 integrity, in order:**
   - Pre-registration order: design log + bar (0.9520, from the
     pre-launch ladder on 20261222) + predictions P1–P4 all committed
     before the first scored ask (git log timestamps vs run-log
     timestamps; run logs carry the argv).
   - The D-seed disclosure was re-anchored honestly (previous-split
     numbers labeled as such) and arm A's seed contains no recipe
     (diff a-seed vs d-seed).
   - Arm D claims: fusion structure in the ask-1 artifact (spot-check
     the transcript's b0 first assistant reply in the goal dir — not
     in the bundle; ask if needed); PASS raw 0.956904 (best_d
     feedback.txt); fresh reseed arm passed on its first ask.
   - Arm A claims: 36 asks, no pass, best 0.900973 (best_a
     feedback.txt), structure greps (re-run them).
   - Derived per-ask raws: recompute the inverse normalization for
     ask 1 (0.9871) and check the record labels them "derived".
   - The subset-difficulty controls (B/D/author on 20261222 train:
     0.9712/0.9748/0.9764) — do they correctly defuse the "clean >
     test" reversal reading?
   - P4 paired D−A clean-half +0.0473 [+0.0258, +0.0747]: reproduce.
4. **Wording discipline**: the README/E2 paragraph claims
   disclosure-vs-cold survives across two models while stating the
   one-task, Qwen-lineage limits; FINDINGS E2 verdict says the same.
   Any sentence that outruns the evidence is a finding.
5. **Regression**: round-2 checklist items that were "fixed" — spot
   re-check ~6 of them (p-value tests in study_hypergeom.py, leak
   anchor file-layer failure, sessions-not-nights wording, split CSV
   + MANIFEST, STARTER rule 5, review-file completeness) to confirm
   no regressions crept in with all the new material.

## What NOT to assume

- Do not assume the E2 model is "stronger" or "weaker" than the
  program model — total params and active params differ in opposite
  directions (35B total/~3B active vs the program model's iq3s CPU
  tier); the record deliberately makes no capability ranking.
- Do not read the E2 clean-half D figure (0.9764) as comparable to
  the OLD-split numbers (0.9565/0.9750) — split generations differ.
