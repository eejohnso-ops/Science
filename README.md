# Overnight Loops Against Real Survey Data

Eight nights, one local LLM, one persistent loop, real Gaia data. A
one-person experiment in whether a small local model driven by a
verifier-in-the-loop harness can do useful work on genuine astronomy
problems — and a measured answer to the more interesting question:
**what information does a loop actually need to improve?**

The short version: the loop is a faithful, fast implementer of
mechanisms you have already verified, and a rare inventor of new ones.
On a fixed ruler (Gaia DR4 RR Lyrae pulsation-mode classification),
the binding constraint at every step was **information quality, not
model capability**. This repo is the full record — goals, verifiers,
seeds, transcripts, negative results included — plus the calibration
discipline that made the numbers trustworthy.

## Setup

- **Harness:** [loop-kit](https://github.com/eejohnso-ops/loop-kit)
  (`persist.py` + `sandbox.py`, two stdlib files): a persistent-mode
  loop — one append-only conversation, an executable hidden verifier
  per round, `SCORE: <0..1>` feedback, branching, plateau detection.
  Pinned at loop-kit commit `ed6a63d` for all runs here.
- **Model:** a local Qwen engine (OpenAI-compatible endpoint), CPU-only,
  `nice -n 19`, no network from the sandbox. Artifacts run sealed
  (stdlib-only import policy, restricted builtins, RLIMIT_CPU/AS).
- **Data:** Gaia DR1→DR4 light curves and RR Lyrae mode labels via the
  Gaia TAP archive (`scripts/fetch_gaia.py`,
  `scripts/fetch_release_modes.py`); HTRU2 pulsar candidates; a planted
  anomaly control. Data is gitignored (URL + md5 recorded in
  `STARTER.md` and `data/`'s manifest) so the repo stays slim and every
  score re-derivable.
- **Budget:** ~6 h overnight runs, 3 branches, 40 iterations.

## The eight goals, in order

| # | Goal | Question | Verdict |
|---|------|----------|---------|
| 1 | `pulsar-rank` | Can the loop beat a hand reference on HTRU2 AP? | Cold-saturated: 42 asks → AP 0.9234, plateau ~0.923, never reached the 0.93 bar |
| 2 | `planted-anomaly` | Can it find an anomaly planted in real Gaia curves? | Rediscovers shape-hypothesis detection overnight; ties its own cold ceiling |
| 3 | `rrlyrae-modes` | A real catalog-labeled science task, cold | **First science PASS** at ask 10: AP 0.9227 vs bar 0.92, beats the hand reference (0.9008) |
| — | label-stability study | Is the ground truth stable? | DR2→DR3→DR4 referee: 0.5–0.7% pool-wide mode flips vs 5.4% in the detector's boundary set (p = 5.2e-8); 9 catalog labels rejected by both later releases (`results/study/`) |
| 4 | `rrlyrae-modes-dr4` | DR4 labels, bar 0.95, told the incumbent's score | Plateaus at 0.9372, **below** the disclosed 0.9437 — numbers don't transfer, code does |
| 5 | `rrlyrae-modes-dr4-warm` | Same, but the champion's code is seeded in-context | PASS at ask 5 (0.9636); 37 further asks: zero raw gain |
| 6 | `dr4-climb` | How much do 42 more honest asks buy on the warm starter? | +0.0001 (one rank position). ~84 warm asks agree on the 0.9637 attractor |
| 7 | `dr4-hint` | Does naming the improvement axis help? | Prose adopted by 100% of branches, everything regressed — the hint itself was a correlation misread as a mechanism |
| 8 | `dr4-fuse` | Does a **verified** formula-level recipe work as disclosure? | **PASS at ask 3**, 23/42 passes, best 0.97496 — a faithful implementation of the disclosed fusion, stopping 0.0011 under the author's own measurement |

## The information ladder (one ruler, arms A–D)

Same DR4 task, same hidden split, same bar (0.97), pre-calibrated
anchors in every arm:

```
A  numbers only, cold:            0.9372   never reached the incumbent
B  warm + champion code:          0.9637   flat over ~84 asks
C  warm + code + named axis:      adopted 100%, regressed  (axis was weak, not the loop)
D  warm + code + verified recipe: realized at ask 3, ceiling = recipe's own height - 0.0011
```

The program's conclusion, pre-registered before arm D ran: the loop
converts verified mechanisms into working, label-free implementations
in single-digit asks, and cannot be pushed past the height of the best
mechanism it was given. One unsolicited new mechanism appeared in
eight nights of ~350 asks — and it was forced by a CPU-kill constraint.
That matches how real "AI discovers an object" stories actually work
(shift-and-stack for TNOs, re-run classifiers for exoplanets, re-search
of pulsar archives): **verified algorithm × un-mined data × cheap
confirmation**, with the LLM as the workforce.

## What's in here

- `STARTER.md` — the operating brief: ground rules (calibrate first,
  hidden splits, continuous scores, sealed sandbox, pre-commit before
  overnight runs).
- `goals/<name>/` — `goal.json` (budgets, branching, stop rules),
  `seed.md` (brief + contract handed to the model), `checks/verify.py`
  (the hidden verifier with its score/rank logic).
- `scripts/calibrate*.py` — the anchor suite per goal: empty file 0.00,
  memorizer 0.00, hand reference ≥0.90. No run launched without this.
- `results/FINDINGS.md` — the full chronological record: every night's
  verdict, every design log, every **pre-registration** (predictions
  written before the run), the corrections where the author was wrong,
  and the negative results.
- `results/nightN/` — archived transcripts, per-branch workspaces, and
  the best artifact per night. `results/night8/best/` is the program's
  best detector (fusion ranker, 0.97496 on the hidden DR4 split).
- `results/study/` — the science deliverables from the label-stability
  study: `mode_corrections.csv` (9 rejected DR2 labels),
  `uncertain_modes.csv`, `label_stability.csv` (full 2,488-star referee).
- `reference/` — the hand-written reference solutions used for
  calibration.
- `results/radio_feasibility.md` — probe record for the next phase:
  public radio-search archives at basement scale.

## Reproducing

1. Install `loop-kit` (separate repo, stdlib-only) and any local
   OpenAI-compatible engine.
2. Fetch data per `scripts/fetch_*.py` (checksums in the logs and
   `MANIFEST`).
3. Re-run any anchor suite: `python3 scripts/calibrate_modes_dr4_fuse.py`.
4. Re-grade any archived artifact against its hidden verifier with the
   sealed sandbox (`loop-kit/sandbox.py`), as the nightly verdicts did.
5. Re-run a night: the exact `persist.py` invocation is at the top of
   each `results/nightN-run.log`.

Expect score drift on non-anchored pieces: model sampling varies; the
anchors and pre-registered reads exist precisely so that variance can't
masquerade as a result.
