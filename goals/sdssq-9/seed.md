Task: write rank.py, a photometric quasar discriminator for real SDSS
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
ordering scores 0.00 and the pass bar - average precision 0.9800 - scores
1.00. Quasars are ~45% of the graded pool, so a lazy ordering scores
near 0. For calibration, measured on this exact pool: ranking by any
single color lands AT OR BELOW random here (the contaminants were chosen
to match quasar colors), while a plain hand-fit logistic regression over
the color features reaches 0.8000. You ARE starting from scratch: no
starting artifact is given, and the mechanism - features, learner,
ensembles - is yours to invent.

A compute note that matters: rank() runs in a sandboxed subprocess with
a 240 s CPU limit and 2 GiB memory. Plain SGD / gradient-boosting passes
over 8,060 training objects are comfortably in budget; all-pairs
nearest-neighbor machinery is not.
