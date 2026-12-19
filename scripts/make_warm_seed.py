#!/usr/bin/env python3
"""Build goals/rrlyrae-modes-dr4-warm/seed.md: the goal-4 seed with the
night-3 champion embedded as the STARTING artifact (warm start).

Provenance rule: the embedded code is byte-identical to
results/night3/best/rank.py (raw AP 0.9437 under this grading), fenced as
python. The seed's context paragraph is rewritten from score-disclosure
to code-disclosure: the variable under study is CODE vs NUMBERS as the
transferable unit (night-3 vs night-4 evidence).
"""
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent
GOAL4_SEED = ROOT / "goals/rrlyrae-modes-dr4/seed.md"
CHAMPION = ROOT / "results/night3/best/rank.py"
OUT = ROOT / "goals/rrlyrae-modes-dr4-warm/seed.md"

COLD_SENTENCE = """For context: single statistics ranked
by themselves land well below the bar (no named one is enough), a
hand-built blend of light-curve shape statistics reaches 0.9102, and a
previously evolved detector - one that combined distribution moments with
a bounded period grid - reaches 0.9437 on this exact grading. The bar
sits above the best solution that exists, so you must improve on what is
known: better noise handling, better shape estimators, or better learned
combinations than any published attempt."""

WARM_SENTENCE = """For context: single statistics ranked
by themselves land well below the bar (no named one is enough), and a
hand-built blend of light-curve shape statistics reaches 0.9102. You are
NOT starting from scratch: the best solution so far - raw AP 0.9437 on
this exact grading - is reproduced in full below. Your task is to
IMPROVE on it: better noise handling, better shape estimators, or better
learned combinations than what this artifact already does."""

SECTION = """
------------------------------------------------------------

STARTING SOLUTION - raw AP 0.9437 under this exact grading. Keep what
works, change what does not. Your reply must be the COMPLETE replacement
rank.py: every line of the whole file, from first import to last
function, inside ONE fenced block. A diff, a patch, a snippet, or prose
scores 0. Everything about the starter is fair game: its statistics, its
weights, its period grid, its pseudo-label training - but each ask must
be a full working file that runs within the 120 s CPU limit (the starter
itself runs in ~40 s, so leave yourself margin).

```python
{code}
```
"""


def main():
    seed = GOAL4_SEED.read_text(encoding="utf-8")
    assert COLD_SENTENCE in seed, "goal-4 seed text changed; update this script"
    seed = seed.replace(COLD_SENTENCE, WARM_SENTENCE)
    code = CHAMPION.read_text(encoding="utf-8").rstrip("\n")
    marker = "Reply with exactly one fenced block containing the whole rank.py, and\nnothing else."
    assert marker in seed, "reply-instruction line moved; check seed"
    seed = seed.replace(marker, SECTION.format(code=code).strip() + "\n\n" + marker)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(seed, encoding="utf-8")
    print("wrote", OUT, "(%d chars)" % len(seed))


if __name__ == "__main__":
    main()
