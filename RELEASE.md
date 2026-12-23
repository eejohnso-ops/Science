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
3. **Gaia LPV x PS1 cross-survey ruler (gaia-ps1-1, 2026-12-23):** first
   cross-survey ruler (Gaia LPV labels x PS1 mean-stack features, MAST
   vo-tap join). Structural detectability-shortcut kill: eligibility =
   complete 32-feature contract (PS1 missingness alone predicts LPV at
   AP 0.93-0.996). Engine champion reached raw AP 0.989178 vs the +2-sigma
   bar 0.9894 - a 0.000222 miss, program-tightest. At closeout (sealed
   families E/F, sha256-verified before grading) the champion replicated
   honestly OUT-OF-CAP - 16/16 wins vs the hand logistic, mean +0.0037,
   author-vs-family gaming gap 0.00028 (program best) - but died SIGXCPU
   17/17 at the 300 s contract cap: the **cap-edge finding** (a night
   score whose in-cap validity is a ~5 s margin of load luck; true
   artifact demand measured 330-355 s). Nights 2-3 (same ruler, cap 400 s, fresh sealed families G/H then
    I/J, one seeded-workspace accumulation attempt) went DOWNWARD -
    0.985922, then 0.983875 - each ended by an engine repetition
    pathology (no-artifact storm; identical-replay plateau; the seed
    itself was overwritten at ask 1). Arc CLOSED for this engine at
    3/3 bar refusals: honest frontier estimate ~0.989 vs the 0.9894
    bar, the engine's best artifact the only thing ever measured above
    the hand reference (+0.0037, paired 16/16).
4. **Method contributions:** sealed-commitment referee protocol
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
   XOR seed constants). The cross-survey champion
   (`results/nightgaia_ps1/champion_i32_raw0p989178.py`) regrades the
   same way through `goals/gaia-ps1-1/checks/verify.py` - call
   `load_split(seed=<your_secret>)` with any seed you invent.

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
