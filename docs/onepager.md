# Science on a leash: LLM artifacts improved by scored loops against sealed rulers

*One-pager, 2026-12-22. Full record: `results/FINDINGS.md` (append-only). Repro pin: tag `publication-20261220` + pinned loop-kit tags `pin-sweep-a92fd61`, `pin-pipeline-880b99e`.*

## The program

Open-weight LLMs are placed in charge of improving a scoring artifact
(`rank.py`) against a **verifier the model never sees the source of**,
run by a persistent loop (`loop-kit/persist.py`): N branch
conversations, each round writing code, each submission graded
sandboxed (CPU/memory caps, import policy), scored continuously
(average precision vs a prevalence floor), with branch control
(reseed/fork/retire) driven by the score. Nothing about the task,
verifier, or ceiling is told beyond the task statement and a disclosed
reference level.

**The ruler (sdssq, "program 2")**: real SDSS DR17 SpecPhotoAll
photometry, **spectroscopic** QSO-vs-star labels — no planted signals.
16,120 unique objects (7,257 QSO / 8,863 star), 50/50 hidden split
(prevalence 0.4524), features = 20 floats (model + PSF ugriz mags and
errors); positions and spectroscopic redshift never cross the
contract. The series file is local-only; its md5 (which seeds the
split) is public in the MANIFEST.

## Method discipline (the actual contribution)

- **Pre-register before first scored ask**: bar, anchors, and falsifiable
  predictions (now P1–P42) written before the loop ever asks.
- **Referee families held in reserve**: fresh split seeds written down
  before each scored run and first-used only at closeout (20261221–23
  capstone; 20270110–17 Night-16; 20270120–27 Night-16w; 20270140–47 +
  20270210–17 Night-Gaia1, minted under a **sealed sha256 commitment
  committed before ask 1** — the seeds themselves stay off-repo, the hash
  proves they were fixed pre-launch, closeout verifies it). A
  claimed gain must replicate on untouched splits, paired per seed.
- **Corrections are append-only** (27 so far, including against the
  record's own claims — e.g. correction 26: a "3090 arm" had silently
  run on the program engine because a launch omitted `--url`;
  correction 27: a "burned" family wasn't actually burned).
- **Negative results are the default payload**: two nights of
  hand-built synthetic rulers died the same way (the "oracle anchor"
  was an estimator bound, not a Bayes bound); one aborted night burned
  its whole 48-ask budget on a verifier-contract bug before the run was
  killed (correction 25). All recorded as interruptions.

## Headline result (2026-12-21)

An **unreachable-bar** design — pass line set above every artifact
known to exist at launch (0.9930 vs champion 0.989952 and a
hand-boosted ceiling 0.9808) — ran 12 h / 546 scored asks / 92
rounds. **No PASS**, and that was the point: the loop's graded best
climbed to **0.991641 (+0.00169)** and the gain **replicated on 8/8
reserved referee splits** (paired deltas +0.00129…+0.00172, mean
**+0.001556**) — the first transferable improvement in the program.
Mechanism forensics (diff before claiming): the model's champion
(403 lines, 64% similar to the seed) built a **new feature family** —
per-object PSF-vs-photo color-residual vectors across all five bands —
a faithful extension of the disclosed recipe, not a re-tune.

Caveat resolved: the 3090 cold-arm replication (goal `sdssq-16w`,
qwen4-35b-a3b, two pre-registered prediction blocks) got judged with the
identical protocol — **no detectable arm difference** under the pre-
registered 12/16 + per-family rule. The cold arm's own champion was
ungradeable on most fresh referee splits because it runs at **100% of
the sandbox CPU wall** — and it independently re-discovered the same
PSF-residual feature family as the winning arm: convergent discovery.
The +0.0016-class gain replicated on **both** reserved referee families:
16/16 seeds (8/8 on A, 8/8 on B).

## Second ruler (Gaia LPV, night of 2026-12-22): first PASS, and the
## referee immediately punctures its headline

A fresh ruler chosen by pre-run feasibility gates: Gaia DR3 `vari_summary`,
ranking long-period variables one-vs-rest (50,000 sources, prevalence
1.4%, 54 variability stats; md5-pinned ESAC harvest). Error anatomy
before launch said the headroom was *findable structure*, not sdssq-style
label noise. **[Correction, same day: "the headroom was *findable
structure*" was wrong. A pre-registered hand ceiling probe — two-stage
boundary expert, interaction features, bagging, stacked — moved the
ladder by at most +0.001 (threshold: +0.015). The anatomy correctly
ruled out label noise but over-read that as climbability: the
contaminants are feature-INDISTINGUISHABLE under the 54-stat contract,
so Bayes sits at ~0.92-0.93 there. The author committed the program's
founding error — estimator reach read as Bayes ceiling — on the
optimistic side, caught for zero model tokens and zero referee
families.]** The bar (raw AP 0.9400) sat above every hand number measured
that day. Result: **first verifier PASS in the program** — champion raw
AP 0.9451, found at ask 43, run exited at 503 asks.

Then the sealed referee families spoke, paired per seed against the hand
boost ladder on 16 unseen splits: **4/8 + 4/8 wins, mean −0.002. Parity,
not breakthrough** — and the author-split gaming gap is 0.017 (P48 FAIL).
Root cause recorded as a methodology finding: with ~350 positives, AP
split-to-split noise is ~0.02, and the hand ladder itself scores 0.9418
*on the graded split* — the bar was below what a hand model achieves on
that draw. Pre-registration stayed honest (provenance quoted, bar fixed
pre-ask-1); the calibration design, not the discipline, was wrong. Both
arms of the loop economics changed on the new ruler too: champion CPU
2.2% of the cap (sdssq's ran at ~100%), fresh grades 21 s, and the new
opt-in **score cache** memoized 60.6% of verdicts (6/6 fresh-regrade
integrity audit, cap-kills included). The loop found the sdssq
engineering signature again — cross-band colors and ratios — without
finding sdssq-sized headroom.

## Measured loop economics

- Asks are cheap (9–60 s, prefix-cache reuse ~0.97–0.99); **grading
  paces everything** (130–240 s single-threaded each). Under pipelining,
  grade-parallel 3–4 already saturates a 6-branch round (an A/B probe
  for gp9 bought 10–15%, not 2×).
- Plateaus re-grade unchanged artifacts (97.8% md5-stable at one-minute
  cadence): implemented as opt-in `--score-cache` (pin-scorecache-ecb03a0),
  first scored use night Gaia-1: 60.6% of verdicts memoized, integrity
  audited 6/6 against fresh regrades.
- CPU budget honesty: the sdssq champion runs at 95% of the sandbox cap
  (222–229 s of 240 s) — flagged, not celebrated; the Gaia-1 champion uses
  2.2% — the cap is a ruler property, and both extremes were pre-watched.

## What it means

Small, boring, *verified* improvements are obtainable by looped LLM
self-improvement on real-data tasks, and the binding constraint is not
model cleverness but **ruler construction and referee hygiene**. The
ceiling that matters is the Bayes/physics ceiling of the task; every
failure in this record was the loop (or the author) confusing an
estimator's reach for that ceiling — and only sealed, pre-registered,
burn-on-use splits can tell the difference.
