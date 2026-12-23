# Release v1 — sealed-ruler loop experiments (2026-12-22)

Repo: this project (Science) — goal authoring, rulers, verdicts.
Harness: `loop-kit` (separate repo), pinned tags: `pin-sweep-a92fd61`,
`pin-pipeline-880b99e`, `pin-scorecache-ecb03a0` (never modify pins mid-run).

## What this repo is

A program that puts open-weight LLMs in charge of improving a scoring
artifact (`rank.py`) against hidden verifiers on real astronomical data,
under pre-registration discipline: bars and falsifiable predictions
before the first scored ask; hidden split seeds (referee families)
minted pre-launch, committed as sha256 seals, first-used only at
closeout; append-only corrections (27+); fresh-split paired regrades
beside every improvement claim. Start with `docs/onepager.md`; the full
record is `results/FINDINGS.md`.

## Headline results (honest versions)

1. **sdssq arc (nights 9–16w, CLOSED):** real SDSS spectroscopic
   QSO-vs-star labels; loop climbed +0.00169 over the launch horizon;
   the gain replicated 16/16 across two sealed referee families; the
   residue was proven label-noise-bounded (error anatomy) — no
   headroom left. Convergent discovery: two independent arms built the
   same PSF-residual feature family.
2. **Gaia LPV night (gaia-lpv-1, CLOSED):** first-ever verifier PASS
   (0.9451 vs bar 0.9400) — punctured at closeout by sealed families:
   parity (4/8+4/8 wins, mean −0.002) vs the hand ladder on 16 unseen
   splits; author-split gaming gap 0.017. A pre-registered hand ceiling
   probe then showed the ruler's Bayes limit ~0.92–0.93 under the
   54-stat contract: no headroom to mine. Both the PASS and the
   failed headroom hypothesis are in the record, corrected the same day.
3. **Method contributions:** sealed-commitment referee protocol
   (sha256 before ask 1, verified at closeout — survives crash-
   integrity: seeds ungraded iff grading never started); score-cache
   (opt-in memoization, 60.6% of a scored night's verdicts, integrity
   audited 6/6); ruler feasibility laddering (model-free probes before
   any scored asks: harvest → prevalence ladder → anatomy → ceiling).

## Reproducing any number here

1. Fetch data per `data/dr16q/MANIFEST` or `data/gaia_vari/MANIFEST`
   (md5 + exact query recorded; Gaia via ESAC anonymous TAP, ~50k-row
   cap; sdssq per STARTER.md). Data itself is gitignored.
2. `python3 scripts/gaia_regrade.py --artifact
   results/nightgaia1/champion_i43_raw0p945079.py --seed <your_secret>`
   — grades the archived champion AND the hand ladder on a split you
   invented. This is the intended external referee: seeds we have
   never seen.
3. sdssq champions (`results/night16*/`, `night9*/`) regrade via their
   goal `checks/verify.py` (same pattern; split derives from file md5
   XOR seed constants).

All harness invocations: `~/Projects/loop-kit/persist.py --goal
goals/<name>/goal.json ... --url <engine>` (engine choice and every
nondefault flag are pre-registered per night; see FINDINGS launch blocks).

## Known limits (do not skip)

- Sandbox = deterrence, not containment (pure-python allow-list +
  rlimits; attribute-chain escapes documented in loop-kit README).
- AP on ~350-positive splits carries ~±0.02 split-to-split noise; bars
  must be calibrated on the GRADED splits (lesson of gaia-lpv-1).
- Every "ceiling" quoted here is an estimate until a ceiling probe
  (targeted hand mechanisms) says otherwise — the program's failure
  mode has fired in both directions (synthetic rulers low, Gaia LPV
  high) and both are recorded.
- The loop learns nothing across nights; the artifact and this record
  carry everything.

## Status at tag time (2026-12-22)

Ruler search open (cross-survey probe running: label and features from
different instruments — the pattern both closed rulers imply). All
referee families burned; the next scored run mints new sealed ones.
3090 engine idle. Queue daemon + monitor (:8791) supervise overnight
work.
