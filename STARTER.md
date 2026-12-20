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
5. **No network from verify.py or the artifact** — a policy, not a
   wall: artifacts run under loop-kit's import policy, which deters and
   names shortcuts but is not containment (attribute chains escape it;
   see loop-kit README "Honest limit" and findings correction 3). The
   hidden labels were protected by split secrecy — but NOTE (round-2
   review): this repo now COMMITS the split (source_ids + labels) and
   the seed constant is in verify.py. Historical runs predate that;
   any FUTURE run on this ruler needs a fresh holdout split or
   OS-level isolation, not secrecy.
6. **Stdl-only is a POLICY, enforced in two layers.** The box *has*
   numpy 2.2.4 + scipy 1.15.3 in system python (apt dist-packages); sklearn is
   absent. (The brief's original "no numpy (verified)" was a broken check:
   `python3 -c "import numpy"` prints nothing on *success*.) Enforce intent,
   don't rely on absence — and note WHY layer 1 alone fails: a deterministic
   split + filesystem access = perfect memorization (the artifact can re-implement
   the split and read held-out labels from the CSV), so a pure stdlib-allow-list
   check that still allows os/pathlib fails the memorizer calibration anchor.
   - **Layer 1, AST import policy (default-deny).** Allow-list ONLY computational
     stdlib: math, statistics, random, itertools, functools, collections, operator,
     copy, dataclasses, typing, enum, re, bisect, heapq, array, struct, fractions,
     decimal, json. Default-deny beats "stdlib_module_names minus a deny-list":
     the AST sees only `import` statements, so permitting importlib or builtins
     leaves `importlib.import_module("os")` invisible. Violation = score 0 with a
     diff line naming the illegal import AND printing the allow-list.
   - **Layer 2, runtime sandbox.** Run rank.py in a subprocess: builtins with
     open/eval/exec/compile removed and `__import__` REPLACED by a guarded importer
     against the allow-list (removing `__import__` outright breaks every import —
     the `import` statement calls it — which would false-zero honest solutions).
     cwd = empty scratch dir; RLIMIT_CPU ~120 s; RLIMIT_AS ~2 GiB (RAM courtesy to
     the engine). Contract reinforces this: rows arrive IN MEMORY as arguments —
     the artifact has no legitimate reason to touch disk.
   - **Calibration anchors for the sandbox itself:** memorizer fixture (guarded
     `__import__("os")` to open the CSV) → 0; importlib-bypass fixture → 0;
     POSITIVE control — the hand-written reference solution must run through the
     full sandbox path and still score ≥0.90 (a sandbox that false-zeros good
     solutions burns loop rounds).
   - **Honesty:** a pure-Python sandbox deters shortcut-seeking, it does not
     contain a determined adversary (`__subclasses__` chains exist). The threat
     model is a small model reaching for an easy look, not an attacker; RLIMIT
     guards against a runaway, not malice.
   - **Don't build this from scratch:** loop-kit ships it as
     `~/Projects/loop-kit/sandbox.py` (`check_imports` + `run_artifact`, 17 tests)
     — same two layers, same guarded-`__import__` subtlety. Start from it; pass a
     goal-specific `allow=` if `rank.py` needs something outside the default list.
7. **Record-keeping is type-stratified** (adopted after external
   review round 4, 2026-12-19 — reviewer's process judgement).
   PRE-SCORE blocks (pre-registrations, amendments, launch gates) and
   third-party review bodies are APPEND-ONLY: their value is that
   they were not changed after their timestamp, so corrections are
   dated blocks pointing at the text, never in-place rewrites or
   silent deletions. EXCEPTION (round 5): RESTORING reviewer text
   verbatim into a review body, with a one-line provenance note, is
   permitted — it is restoration, not rewriting. The restored text
   must be COMPLETE, and author commentary belongs in the triage
   section, never inline. Results prose MAY be corrected in place, but
   only inside a correction that QUOTES the original sentence.
   Commit messages are immutable history: when a committed message
   turns out wrong, name it in a corrections block — do not pretend
   it said something else.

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
— or whatever shape you define in goal.json — returns the candidate rows
ordered most-pulsar-like first. The loop edits only this file
(`target_file = "rank.py"` in goal.json).

**Verifier design requirements** (you write `goals/pulsar-rank/checks/verify.py`):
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
  `~/Projects/csvstats/goals/csvstats/checks/verify.py` (the exemplar:
  11 fixtures embedded, calibrated reference, spec-edge feedback; its
  `goal.json` + `seed.md` next to it are the goal-authoring exemplars
  too. NOTE: the `csvstats` and `llm-serve` projects referenced in this
  brief are private and not published; `goals/rrlyrae-modes-dr4-fuse/`
  in this repo is a published exemplar of the same patterns.)
- Anti-cheat: no reading the held-out labels from disk. The CSV contains
  labels on every row, so the split cap must be airtight — think it
  through before writing it, then write a test that a memorizer cannot
  score 1.00.

**Pass bar:** round 1 pass is not expected. What we're measuring is the
curve: does the reseed ladder + `best/` archive + diff feedback climb
PR-AUC across a night? Record what happens either way.

## Run commands (verified against persist.py's argparse)

```bash
# scaffold: writes goals/pulsar-rank/{goal.json, seed.md, checks/}
python3 ~/Projects/loop-kit/persist.py scaffold pulsar-rank

# smoke round from this project directory — small budgets first:
python3 ~/Projects/loop-kit/persist.py --goal goals/pulsar-rank/goal.json \
    --branches 3 --iterations 6 \
    --hold-file /dev/shm/qwen-swap-hold-cpu

# overnight shape (mirrors the origin project's nightly script - private,
# unpublished):
nice -n 19 python3 ~/Projects/loop-kit/persist.py \
    --goal goals/pulsar-rank/goal.json \
    --branches 3 --iterations 40 --wall-s 21600 --yield-poll-s 30 \
    --hold-file /dev/shm/qwen-swap-hold-cpu \
    --engine-log /var/lib/docker/ik_llama.cpp/strata-cmp-iq3s/strata.log
```

Rounds/plateau/ladder knobs live in goal.json, not the command line —
see `~/Projects/csvstats/goals/csvstats/goal.json` for the exact keys:
`branch {reseed_after, nudge_after, ticket_floor}`,
`budget {wall_s, iterations, output_tokens, context_tokens}`,
`stop {plateau_after}`. Transcripts + workspace live under
`goals/pulsar-rank/` (transcript.jsonl; `--resume` continues it; `best/`
appears on any pass). Exit codes: 0 = goal passed, 1 = not passed — a
plateau stop is the experiment ANSWERING, not a crash.

Start with the smoke invocation, watch it, then decide about the
overnight run.

## Suggested first moves (in order)

1. Read loop-kit README + design doc; the four prehistory nights that
   shaped the rules below live in `~/Projects/llm-serve/bench-results/FINDINGS.md`
   (private, unpublished — their conclusions are restated in this repo's
   STARTER rules and loop-kit's design record).
2. Fetch + checksum + inspect the data (row count, label balance,
   feature ranges — a 20-line script, stdlib).
3. Write the reference solution FIRST, by hand. Run it; note its PR-AUC.
4. Write goal.json (via scaffold) + seed.md + checks/verify.py around the
   reference's PR-AUC; calibrate (reference ≥0.90, empty 0.00, memorizer
   <1.00, numpy-import attempt scores 0 — demonstrate all four).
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
