#!/usr/bin/env python3
"""Build goals/rrlyrae-modes-dr4-fuse/seed.md (arm D): the goal-7 seed's
starter (night-6 best, raw 0.963718, byte-identical) with the night-7
noise note REPLACED by a VERIFIED mechanism disclosure from
scripts/ensemble_check.py: rank-fusing two complementary shape families
measured at raw 0.9748 on this exact grading.

The disclosure is formula-level and label-free: family (a) must be
implementable without any training labels (the loop never has them),
so the note spells out the fixed-sign moment blend, not the author's
offline-fit weights.
"""
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent
SEED7 = ROOT / "goals/rrlyrae-modes-dr4-hint/seed.md"
OUT = ROOT / "goals/rrlyrae-modes-dr4-fuse/seed.md"

NOTE_START = "SCIENTIFIC NOTE"
NOTE_END = "Reply with exactly one fenced block"

FUSION_NOTE = """VERIFIED MEASUREMENTS - a mechanism that already clears
the bar (author-side, measured through this exact verifier on this
exact grading, not predictions):

Adding a SECOND, INDEPENDENT scoring family inside rank.py and fusing
ranks works. Concretely: family (a) built ONLY from the same
random-phase magnitude moments the starter already computes - skew,
kurtosis, amplitude, lag-mad/sd - but scored by a logistic model fit
to ITS OWN pseudo-labels (no period folding, no grid) scores raw AP
0.9564 on its own. Rank-fusing its ordering with the main pipeline's
ordering - each curve's two ranks averaged, then re-sorted (1:1) -
scores raw AP **0.9761**; a 2:1 weighting scores 0.9757. Both are
above this goal's pass bar, and everything needed (pseudo-labels,
moments, rank arithmetic) is label-free.

One trap measured too: an UNFITTED fixed-sign moment blend (just
z(skew) - z(kurt) - z(amplitude), no pseudo-label fit) scores only
0.8396 alone and drags the fusion DOWN to 0.958. The fit-to-pseudo-
labels step is what makes family (a) good enough to fuse. Nothing
external can be read; implement both families inside rank.py.

Your task: implement the second family and the rank fusion inside
rank.py and clear the bar.
"""


def main():
    seed = SEED7.read_text(encoding="utf-8")
    a = seed.index(NOTE_START)
    a = seed.rindex("-----", 0, a)          # section separator above the note
    b = seed.index(NOTE_END)
    seed = seed[:a] + "-" * 60 + "\n\n" + FUSION_NOTE + "\n" + seed[b:]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(seed, encoding="utf-8")
    print("wrote", OUT, "(%d chars)" % len(seed))
    s = seed.index("```python\n") + len("```python\n")
    e = seed.index("\n```", s)
    champ = (ROOT / "results/night6/best/rank.py").read_text().rstrip("\n")
    assert seed[s:e] == champ, "starter embed changed"
    assert "0.9761" in seed and "0.9637" in seed
    print("starter embed byte-identical; disclosures intact")


if __name__ == "__main__":
    main()
