# Science project — findings

## Goal 1, night 1 (2026-12-18): the ladder climbs to the simple-model plateau, not past it (42 requests, 14 rounds, budget stop)

Setup: `goals/pulsar-rank/` (HTRU2 hidden-split average precision, pass bar
raw AP >= 0.9300, loop-kit sandbox, 3 branches, temp 1.0, ladder
reseed_after 2 / elite_reseed / ticket_floor 4). Records: `results/night1-run.log`,
`results/transcript.jsonl`, `results/best/`, `results/night1-workspace/`.

**Curve (per-round best, normalized score):**
0.7926 -> 0.9614 -> 0.9614 -> 0.9903 -> 0.9903 -> 0.9913 -> 0.9913 ->
0.9913 -> 0.9897 -> 0.9913 -> 0.9921 -> 0.9921 -> 0.9913 -> 0.9917.
Best 0.9921 = raw AP **0.9234** (reference 0.9202, cold-draft best 0.9229,
bar 0.9300; final gap 0.0066 raw AP). The run answered its question without
passing: the curve is a steep climb to a hard plateau at ~0.923, reached by
round 11-12 and never seriously challenged after.

**Ask economics:** 42 asks = 29 scored, 11 zeros (~10 of them RLIMIT_CPU
self-kills - temp-1.0 rewrites kept inventing training loops over the
120 s budget), 2 no-fence. 987,187 prompt tokens at 94.8% box reuse;
each ask ~80-160 s wall. Wasted-ask rate (~30%) is the loop's main cost.

**Ladder evidence (live, first on a science goal):**
- reseed(fresh) at ask 24 -> b8: drew 0.0, then no-fence, retired - the
  fresh-arm lottery behaves as measured on bench-order nights.
- **reseed(elite) at ask 30 -> b9 produced the run best (0.9921) on its
  FIRST ask** - score 0.9913 -> 0.9921 by *improving* the archived artifact
  (raw 0.9227 -> 0.9234). bench-order night 3 found elite arms reproduce the
  best file; with `best/feedback.txt` shipped alongside (the night-4 fix),
  the elite arm improved it. Mechanism upgrade confirmed on a second goal.
- stagnation never fired: +0.0002..0.0008 raw-AP gains (display noise-scale)
  reset the 6-round clock each time; the run died on the 40-ask budget, not
  a plateau stop. Plateau semantics keyed to score *display* will outlive
  any real plateau at this precision.

**Verdict for goal 1:** the harness question is answered affirmatively and
the model's ceiling on this task is measured: inside a 120 s CPU / stdlib
sandbox, this model reliably (re)builds plateau-class rankers (~0.920-0.923,
three independent probes confirm this is the linear/stump plateau) and the
loop adds only ~+0.0005 over its own best cold attempt across a night.
0.9300 sits in heavy-ensemble territory the sandbox makes expensive to
reach, so "pass overnight" would need either a bar inside the reachable
band (e.g. 0.9260) or a task where the reachable plateau is further from
cold capability. That second option is the planted-anomaly goal - unpark it.

Side findings banked:
1. **Elite arm + archived feedback = improve, not echo** (see above).
2. **Temperature 1.0 costs ~30% of asks** to crashes/limit-kills on
   long-training artifacts; a single-shot contract fix (one fenced block
   that must run under RLIMIT) has no cheap guard - candidate guard:
   feedback could name the limit (done: kill lines now name RLIMIT).
3. **Stagnation needs a meaningful-epsilon** (or raw-AP precision) when the
   score is a normalized 0..1 float: at 4dp, 0.9913 vs 0.9921 keeps a dead
   search alive for 3 more rounds.
4. **Cold-solve bar design lesson (earlier today, see commit d47d2e0):**
   anchoring pass at a hand reference is only safe after measuring the
   model COLD against it; smoke 1 passed 3/3 cold against the plain-logistic
   reference and forced the absolute-bar redesign.
