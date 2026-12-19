# Loop Sessions Against Real Survey Data

Eight sessions, one local LLM, one persistent loop, real Gaia data. A
one-person experiment in whether a small local model driven by a
verifier-in-the-loop harness can do useful work on genuine astronomy
problems — and a measured answer to the more interesting question:
**what information does a loop actually need to improve?**

("Nights" appear throughout as the program's own session labels. Fact
check, per the external review: all eight sessions ran inside one ~28-hour
span on 2026-12-18/19, ask-compute 7–67 minutes each; only session 5
launched in the evening. FINDINGS correction 15.)

The short version: the loop is a faithful, fast implementer of
mechanisms you have already verified, and a rare inventor of new ones.
On a fixed ruler (Gaia DR4 RR Lyrae pulsation-mode classification),
the binding constraint at every step was **information quality, not
model capability**. This repo is the full record — goals, verifiers,
seeds, transcripts, negative results included — plus the calibration
discipline that made the numbers trustworthy, **and an external audit
that caught this program's own errors** (`results/reviews/`). Read the
audit first if you want to know how much to trust the rest.

## Setup

- **Harness:** [loop-kit](https://github.com/eejohnso-ops/loop-kit)
  (`persist.py` + `sandbox.py`, two stdlib files): a persistent-mode
  loop — one append-only conversation, an executable hidden verifier
  per round, `SCORE: <0..1>` feedback, branching, plateau detection.
  Pinned at loop-kit commit `ed6a63d` for all runs here (later commits
  are post-review doc/test fixes; harness behavior unchanged).
- **Model:** a Qwen-family chat model (engine id `qwen4exp-node0`),
  iq3s-class quantization, served by an ik_llama.cpp-derived layer
  ("strata") at an OpenAI-compatible endpoint. CPU-only, `nice -n 19`.
  Artifacts run under loop-kit's **import policy** (stdlib allow-list,
  restricted builtins, RLIMIT_CPU/AS). Be clear about what that is and
  is not: it deters and names shortcuts; it is *not* containment —
  attribute chains (`random._os`, `typing.sys`) escape it, and the
  calibration suite now proves a label-leak artifact would score 1.0
  (FINDINGS correction 3). Ruler honesty here rests on the author
  reading every winning artifact + independent re-grades, not on the
  sandbox.
- **Data:** Gaia DR1→DR4 light curves and RR Lyrae mode labels via the
  Gaia TAP archive (`scripts/fetch_gaia.py`,
  `scripts/fetch_release_modes.py`); HTRU2 pulsar candidates; a planted
  anomaly control. Raw CSVs are gitignored; the **checksums
  (`data/gaia/MANIFEST`) and the full graded split as source_ids
  (`data/gaia/split_source_ids_20261221.csv`) are committed**, so the
  hidden split is byte-independent.
- **Budget:** 3 branches, 40 iterations, 6 h wall ceiling — never
  approached: real per-session ask-compute was 7–67 minutes
  (306 scored asks total).

## The eight goals, in order

| # | Goal | Question | Verdict |
|---|------|----------|---------|
| 1 | `pulsar-rank` | Can the loop beat a hand reference on HTRU2 AP? | Cold-saturated: 42 asks → AP 0.9234, plateau ~0.923, never reached the 0.93 bar |
| 2 | `planted-anomaly` | Can it find an anomaly planted in real Gaia curves? | Climbs raw AP 0.544→0.6745 overnight from feedback (bar 0.70): rediscovers detrending + shape-hypothesis detection, misses the reference's conditioning trick |
| 3 | `rrlyrae-modes` | A real catalog-labeled science task, cold | **First science PASS** at ask 10: AP 0.9227 vs bar 0.92, beats the hand reference (0.9008) |
| — | label-stability study | Is the ground truth stable? | DR2→DR3→DR4 referee: 0.5–0.7% pool-wide mode flips vs 5.4% in the detector's boundary set (hypergeometric P(X≥9)=8.6e-7, `scripts/study_hypergeom.py`); 8 catalog labels rejected + 1 reclassified as two-mode by both later releases (`results/study/`) |
| 4 | `rrlyrae-modes-dr4` | DR4 labels, bar 0.95, told the incumbent's score | Plateaus at 0.9372, **below** the disclosed 0.9437 — numbers don't transfer, code does |
| 5 | `rrlyrae-modes-dr4-warm` | Same, but the champion's code is seeded in-context | PASS at ask 5 (0.9636); 37 further asks: zero raw gain |
| 6 | `dr4-climb` | How much do 42 more honest asks buy on the warm starter? | +0.0001 — inside sampling noise (<0.01) on this ruler. The real finding is FLATNESS: across ~84 warm asks no mechanism beat the 0.9637 attractor |
| 7 | `dr4-hint` | Does naming the improvement axis help? | Prose adopted by 100% of branches, everything regressed — the hint itself was a correlation misread as a mechanism |
| 8 | `dr4-fuse` | Does a **verified** formula-level recipe work as disclosure? | **PASS at ask 3** (b2's ask-3 artifact; 23/42 *ask-level* passes mostly pass-freeze resubmissions), best 0.97496 (95% CI 0.962–0.986) — a faithful implementation of the disclosed fusion, statistically indistinguishable from the author's own 0.9761 |

## The information ladder (one ruler, arms A–D)

Same DR4 task and hidden split (ruler: DR4 labels, split seed 20261221);
per-arm bars A/B 0.95, C/D 0.97; pre-calibrated anchors in every arm:

```
A  numbers only, cold:            0.9372   never reached the incumbent
B  warm + champion code:          0.9637   flat over ~84 asks
C  warm + code + named axis:      adopted 100%, regressed  (axis was weak, not the loop)
D  warm + code + verified recipe: realized at ask 3, landed at the disclosed
   recipe's own height within noise (0.9750 vs author's 0.9761, CIs overlap)

Paired bootstrap (B=1000, scripts/bootstrap_ap.py): D-B = +0.011 [+0.003,
+0.021], B-A = +0.022 [+0.007, +0.046] - the ladder is real; differences
below ~0.01 on this ruler are noise.
```

Arms C and D were genuinely pre-registered (predictions committed ~5–7
minutes before launch; verified against git); arms A and B were designed
the same session as their launches — an honest labeling the external
review forced on us. The pre-registered **BREAK read for arm D was met**;
the conclusion drawn from the ladder: the loop converts verified
mechanisms into working, label-free implementations in single-digit
asks, and over 306 scored asks (eight runs) produced exactly one
unsolicited new mechanism — forced by a CPU-kill constraint. That
matches how real "AI discovers an object" stories actually work
(shift-and-stack for TNOs, re-run classifiers for exoplanets, re-search
of pulsar archives): **verified algorithm × un-mined data × cheap
confirmation**, with the LLM as the workforce.

**Honest caveat (from the external review; see FINDINGS correction 14):**
every number above was tuned and selected on the same hidden split it is
graded on — per-round feedback is computed from test labels, and the
bars themselves were set from author measurements on that split. Treat
these as selection-in-sample values; a fresh-holdout re-grade of the
final detectors is the first task of the next phase. **Uncertainty:**
all headline APs carry bootstrap CIs (`results/uncertainty.txt`);
the program's sub-noise readings ("+0.0001", "ceiling = height − 0.0011")
are retracted (FINDINGS correction 16).

## What's in here

- `STARTER.md` — the operating brief: ground rules (calibrate first,
  hidden splits, continuous scores, sealed sandbox policy, pre-commit
  before overnight runs).
- `goals/<name>/` — `goal.json` (budgets, branching, stop rules),
  `seed.md` (brief + contract handed to the model), `checks/verify.py`
  (the hidden verifier with its score/rank logic).
- `scripts/calibrate*.py` — the anchor suite per goal: empty 0.00,
  leak fixtures 0.00 *with unsealed controls proving the fixture works*,
  hand reference ≥0.90, prior winner must fail a raised bar. No run
  launched without this.
- `results/FINDINGS.md` — the full chronological record plus a dated
  **corrections block**: every night's verdict, every design log, the
  pre-registrations that were genuinely pre-registered, the corrections
  where the author was wrong, and the negative results.
- `results/reviews/` — the external audit (Claude Opus, 2026-12-19) in
  full, with the author's triage.
- `results/nightN/` — archived transcripts, per-branch workspaces, and
  the best artifact per night. `results/night8/best/` is the program's
  best detector (fusion ranker, 0.97496 on the hidden DR4 split;
  re-graded identically by the external reviewer).
- `results/study/` — the label-stability deliverables:
  `mode_corrections.csv`, `uncertain_modes.csv`, `label_stability.csv`,
  summary with the recorded enrichment test.
- `data/gaia/MANIFEST`, `data/gaia/split_source_ids_20261221.csv` —
  committed checksums and the exact graded split (2,478 source_ids).
- `results/uncertainty.txt` (`scripts/bootstrap_ap.py`) — bootstrap
  CIs/SDs for every headline AP on the DR4 ruler.
- `reference/` — the hand-written reference solutions used for
  calibration.
- `results/radio_feasibility.md` — probe record for the next phase:
  public radio-search archives at basement scale.

## Reproducing

1. Install `loop-kit` (separate repo, stdlib-only) and any local
   OpenAI-compatible engine. The verifiers expect loop-kit at
   `~/Projects/loop-kit` by default; set `LOOP_KIT=/path/to/loop-kit`
   otherwise. `goals/*/goal.json` carry the author's absolute paths —
   adjust the `verifier.cmd` path to your clone.
2. Fetch data per `scripts/fetch_*.py`, or bypass byte-exactness
   entirely: the graded split is committed
   (`data/gaia/split_source_ids_20261221.csv`).
3. Re-run any anchor suite: `python3 scripts/calibrate_modes_dr4_fuse.py`
   (expect ALL ANCHORS HOLD + one INFO line: the attribute-chain leak is
   documented, not blockable by policy).
4. Re-grade any archived artifact against its hidden verifier with the
   sealed sandbox (`loop-kit/sandbox.py`), as the nightly verdicts and
   the reviewer did.
5. Re-run a night: the historical invocations (flags and all) are in the
   design logs of `results/FINDINGS.md` and the `STARTER.md` pattern;
   persist.py logs `sys.argv` into each run log from loop-kit `a2e6b51`
   onward.

Expect score drift on non-anchored pieces: model sampling varies; the
anchors and pre-registered reads exist precisely so that variance can't
masquerade as a result.
