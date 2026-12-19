#!/usr/bin/env python3
"""Build goals/rrlyrae-modes-dr4-hint/seed.md: the goal-6 warm seed,
re-based on the night-6 best artifact (raw 0.963718) PLUS a human-style
prose note naming the known failure axis (noise attenuation of phase
moments at low amplitude, per the night-3 disagreement review and the
label-stability study).

Treatment arm 3 of the transfer experiment: numbers-only (night 4) vs
code (night 5/6) vs MECHANISM PROSE (this goal). The note stays at
notebook-prose level - it names the effect, the available quantities,
and the correction idea, but no formulas or code.
"""
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent
SEED6 = ROOT / "goals/rrlyrae-modes-dr4-climb/seed.md"
CHAMPION = ROOT / "results/night6/best/rank.py"
OUT = ROOT / "goals/rrlyrae-modes-dr4-hint/seed.md"

NOTE = """
------------------------------------------------------------

SCIENTIFIC NOTE - a known failure axis of the best attempts so far
(from human review of this detector family's disagreements with the
catalog on the real data):

Almost all residual errors sit in the LOWEST-AMPLITUDE fifth of the
pool (curve scatter, i.e. standard deviation of the magnitudes, below
roughly 0.14 mag). Additive photometric noise convolves with the star's
true light-curve distribution and pulls its shape moments toward
Gaussian: a genuine small-amplitude RRab loses its sawtooth asymmetry
in the moments and starts to look RRc. The starter does not use the
formal per-epoch ERRORS at all (it unpacks them and ignores them).
Those errors let a detector estimate the noise contribution per curve:
observed scatter is roughly true-signal variance plus noise variance.
So a curve's shape statistics can be corrected - remove the expected
noise variance from the observed variance, rescale the moment-based
shape quantities accordingly, or down-weight shape evidence on curves
where the noise variance rivals the observed variance. Flagging this
because nothing tried so far does any of it, and it is where the
remaining errors concentrate.
"""


def main():
    seed = SEED6.read_text(encoding="utf-8")
    # re-base starter: night-6 best artifact byte-identical
    code = CHAMPION.read_text(encoding="utf-8").rstrip("\n")
    a = seed.index("```python\n") + len("```python\n")
    b = seed.index("\n```", a)
    seed = seed[:a] + code + seed[b:]
    seed = seed.replace("raw AP 0.9636", "raw AP 0.9637")
    assert seed.count("0.9637") >= 2, "disclosures not updated"
    # insert the note after the starter section, before the final instruction
    marker = "Reply with exactly one fenced block"
    i = seed.index(marker)
    seed = seed[:i] + NOTE.strip() + "\n\n" + seed[i:]
    # verify single embed, byte-identical
    a = seed.index("```python\n") + len("```python\n")
    b = seed.index("\n```", a)
    assert seed[a:b] == code, "embedded code drifted"
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(seed, encoding="utf-8")
    print("wrote", OUT, "(%d chars); embed byte-identical to night-6 best" % len(seed))


if __name__ == "__main__":
    main()
