# Starter brief — Science project on loop-kit

You are working in a fresh project directory. Read this whole file first.
Everything you need is here or at the paths named below.

## What this project is

The first science goal for **loop-kit**, a persistent-mode loop harness:
it drives one local LLM as an engineer inside its own conversation,
verifies the artifact it produces with an objective hidden verifier, and
feeds the verifier's diff back until the artifact passes. The loop learns
nothing; the *artifact* carries the progress. Read
`~/Projects/loop-kit/README.md` and `~/Projects/loop-kit/docs/design.md`
before touching anything — they are short.

The harness is already built and proven. Your job is NOT to change
loop-kit. Your job is to be the goal author: prepare data, write a good
goal + verifier, calibrate, and run the loop.

## Ground rules (hard-won on another project — do not skip)

1. **Calibrate the verifier before spending any model tokens.** Write a
   reference solution by hand first; it must score ≥0.90 (ideally 1.00).
   An empty file must score 0.00. Bench-order burned three nights
   learning that feedback reachability beats loop quality: if a correct
   solution can't *find* the gap, no amount of looping closes it.
2. **Cap memorization with a hidden split.** The verifier must score on
   rows the artifact never sees. Cap any `data_path()`-style access.
3. **Continuous score** (PR-AUC, not 0/1 accuracy) so the stagnation
   ladder — reseed, elitist improvement, archive of all-time best —
   has gradient to climb.
4. **CPU only, always.** `nice -n 19` for the loop. Never touch the GPU:
   it belongs to a production model server. While any loop runs, pass
   `--hold-file /dev/shm/qwen-swap-hold-cpu` so the GPU swap unit
   leaves the conversation engine alone. The engine is
   `http://localhost:8096/v1`.
5. **No network from verify.py or the artifact.**
6. This box has **no numpy/scipy** — Python 3.13 stdlib only (verified).
   Treat that as a feature: the challenge is real feature engineering
   and learning, not calling sklearn.

## Goal 1 — HTRU2 pulsar-candidate ranking

HTRU2: 17,898 pulsar candidates from the High Time Resolution Universe
Survey (South), 8 continuous features (4 from the integrated pulse
profile: mean/std/kurtosis/skew; 4 from the DM-SNR curve), label 1 =
real pulsar (1,639), 0 = RFI/noise (16,259). Class imbalance ~9%
positives — which is exactly why the score is average precision
(PR-AUC), not accuracy: a lazy classifier that says "no" to everything
scores ~91% accuracy and ~0 skill.

**Fetch (verified live 2026-12-18):**

```bash
mkdir -p data && cd data
curl -O https://archive.ics.uci.edu/static/public/372/htru2.zip
echo "1cfbf71c604debc06dedcbb6c1ccb43f  htru2.zip" | md5sum -c -
unzip htru2.zip        # HTRU_2.csv, HTRU_2.arff, Readme.txt
```

(md5 published by torch_uncertainty. License: CC BY 4.0. If UCI is down,
the original figshare mirror is cited at
https://figshare.com/articles/dataset/HTRU2/3080389 — verify the CSV has
17,898 rows, no header, 9 comma-separated fields per row.)

**Artifact:** one file, `rank.py`. Contract: `rank(data_rows, train_rows)`
— or whatever shape you define in goal.md — returns the candidate rows
ordered most-pulsar-like first. The loop edits only this file
(`target_file = rank.py` in goal.md).

**Verifier design requirements** (you write `goals/pulsar-rank/verify.py`):
- Deterministic seeded split: visible training portion (artifact may
  train on it, memorize it, whatever) + held-out portion the verifier
  scores on. Share the split function with the artifact the way
  csvstats' `data_path()` pattern works, capped by a documented rule.
- Score = average precision on the held-out split, normalized however
  you like, but calibrate: reference solution (e.g. plain logistic
  regression with gradient descent in stdlib on the 8 raw features —
  expect PR-AUC ~0.85-0.90 from published baselines) anchors ≥0.90;
  random ranking anchors 0.0.
- `diff_lines()` feedback must point at the *structural* gap (feature
  transforms, scoring rule), not just the number — mimic
  `~/Projects/csvstats/goals/csvstats-aggregate/verify.py` (the exemplar:
  11 fixtures, calibrated reference, spec-edge feedback).
- Anti-cheat: no reading the held-out labels from disk. The CSV contains
  labels on every row, so the split cap must be airtight — think it
  through before writing it, then write a test that a memorizer cannot
  score 1.00.

**Pass bar:** round 1 pass is not expected. What we're measuring is the
curve: does the reseed ladder + `best/` archive + diff feedback climb
PR-AUC across a night? Record what happens either way.

## Run commands

```bash
# from this project directory, after scaffold + goal + verify + calibration:
python3 ~/Projects/loop-kit/persist.py goals/pulsar-rank/goal.md \
    --rounds 12 --max-calls 40 --branches 3 \
    --hold-file /dev/shm/qwen-swap-hold-cpu \
    --log transcripts/pulsar-night1
```

Start with ONE cheap round (`--rounds 1 --max-calls 6`) as a smoke test,
watch it, then decide about the overnight run. `scaffold` subcommand:
`python3 ~/Projects/loop-kit/persist.py scaffold goals/pulsar-rank/goal.md`.

## Suggested first moves (in order)

1. Read loop-kit README + design doc, and skim
   `~/Projects/llm-serve/bench-results/FINDINGS.md` (entries Dec 14-18)
   — it is the experiment log of the four nights that shaped the rules above.
2. Fetch + checksum + inspect the data (row count, label balance,
   feature ranges — a 20-line script, stdlib).
3. Write the reference solution FIRST, by hand. Run it; note its PR-AUC.
4. Write goal.md + verify.py around the reference's PR-AUC; calibrate
   (reference ≥0.90, empty 0.00, memorizer <1.00 — demonstrate all three).
5. Let the session draft its own seed `rank.py` (don't copy the
   reference into it — that's the model's first attempt, not yours).
6. Smoke round, then commit everything to git before any overnight run.

## Later goals (park these until goal 1 has a verdict)

- **Planted-anomaly light curves:** real open variable-star light curves
  (AAVSO/ASAS-SN) + a planted anomaly set scored by precision/recall.
  Honest because the ground truth is planted. Needs a data design pass.
- **Weight-space programming stretch goal:** per the MIT blog
  (rikiyat.github.io/blog/weight-space-programming/), small-scale only —
  e.g. writing a game policy directly into a tiny net's weights,
  CPU-evaluated. The blog's own negative result (Gemma could remove an
  obstacle, not add an ability) says our small model may hit its ceiling
  fast — which is itself a measurement worth having. Do NOT touch real
  LLM weights on this box (GPU).
