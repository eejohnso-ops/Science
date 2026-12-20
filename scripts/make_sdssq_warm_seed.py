#!/usr/bin/env python3
"""Build goals/sdssq-10/seed.md and goals/sdssq-10x/seed.md (byte-
identical, both arms of goal 10): the goal-9 task text with (a) the
calibration paragraph CORRECTED per correction 17 (single stats are
direction-sensitive; u-g ascending reaches 0.881) and (b) the Night-9
champion embedded as the STARTING artifact (warm start, raw 0.980710).

Provenance rule: the embedded code is byte-identical to
results/night9/champion_rank.py (md5 673c61426f58cecbf0f708d85dea3b36),
fenced as python.
"""
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent
CHAMP = ROOT / "results/night9/champion_rank.py"
OUTS = [ROOT / "goals/sdssq-10/seed.md", ROOT / "goals/sdssq-10x/seed.md"]

HEAD = """Task: write rank.py, a photometric quasar discriminator for real SDSS
objects, to this contract.

Your program must define exactly one function:

    rank(train, test) -> list[int]

Inputs (the verifier calls rank() in-process with real objects,
delivered IN MEMORY - your file may not read any data file):

- train: 8,060 real SDSS objects as [obj, label] pairs, where label is
  1 for a spectroscopically CONFIRMED quasar and 0 for a
  spectroscopically confirmed STAR (galaxies were excluded upstream).
- test: 8,060 more objects from the same pool. Their labels are NOT
  given to you.

Each obj is a dict of 20 floats:

- u,g,r,i,z        the five SDSS model magnitudes (lower = brighter)
- ue,ge,re,ie,ze   their formal photometric errors
- pu,pg,pr,pi,pz   PSF magnitudes in the same five bands
- pue,pge,pre,pie,pze  their errors

The background: every object here was TARGETED as a quasar candidate by
the survey's color-based targeting, then followed up spectroscopically.
Some are real quasars; the rest turned out to be ordinary stars in the
Milky Way. The stellar contaminants sit INSIDE the quasar color region -
that is exactly why they were selected. You are given photometry only:
no position, no spectroscopic information of any kind.

Return a permutation of the test indices 0..8059, most-quasar-like
first. Anything else scores 0.

Scoring: SCORE is the average precision of your ordering against the
hidden labels (quasars are the relevant class), normalized so a random
ordering scores 0.00 and the pass bar - average precision 0.9907 -
scores 1.00. Quasars are ~45% of the graded pool, so a lazy ordering
scores near 0. For calibration, measured on this exact pool: single
statistics are direction-sensitive and several are useful - sorting by
u-g ASCENDING (bluest first) alone ranks at 0.881, by r DESCENDING at
0.772, while a plain hand-fit logistic regression over the color
features reaches 0.8000.

You are NOT starting from scratch: the best solution so far - raw AP
0.980710 on this exact grading, evolved on a predecessor of this task -
is reproduced in full below. Your task is to IMPROVE on it: better
features, a better learner, better ensembling, or better tuning than
what this artifact already does. The bar sits 0.010 ABOVE its score,
above everything ever measured on this pool.

A compute note that matters: rank() runs in a sandboxed subprocess with
a 240 s CPU limit and 2 GiB memory. Tree/boosting passes over 8,060
training objects are comfortably in budget; all-pairs nearest-neighbor
machinery is not.

------------------------------------------------------------

STARTING SOLUTION - raw AP 0.980710 under this exact grading. Keep what
works, change what does not. Your reply must be the COMPLETE replacement
rank.py: every line of the whole file, from first import to last line,
inside exactly one fenced block.
"""

for out in OUTS:
    out.write_text(HEAD + "\n```python\n" + CHAMP.read_text() + "```\n")
    print("wrote", out)
