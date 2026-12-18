# Science project — findings

## Goal 2 design log (2026-12-18): planted-anomaly on real Gaia light curves — bar set above cold by construction, with a seed-replay seal

Data: the brief suggested ASAS-SN/AAVSO; from this box every CfA host is
NXDOMAIN (asassn/prometheus.cfa.harvard.edu are gone), AAVSO bulk needs a
key, MAST only answers via --resolve, and VizieR was 503 all afternoon.
The Gaia archive TAP answered with zero auth, so goal 2 uses
`gaiadr1.phot_variable_time_series_gfov`: per-epoch G photometry for 3,174
real variable-candidate stars (25-230 real epochs, ~350 d baselines;
scripts/fetch_gaia.py, md5 manifest). Task: the verifier seeds a 50/50
curve split and plants one seeded anomaly (flare / single transit /
periodic eclipses / step) into exactly half of the hidden test curves;
rank.py must rank test curves by planted-likeness (AP). The background is
genuinely hard: all pool stars are real variables with 0.2 mag natural
wander - 12x the formal photometric error.

Design findings (author-side, pre-loop):
1. **Seed-replay seal (new anchor class).** Because the labels are
   *generated*, an artifact that guesses the planting seeds could replay
   `random.Random(seed).shuffle` and get AP=1.0 from inside the sandbox.
   The split/plant seeds are now XOR-mixed with the md5 of the data file
   (unreachable in-memory): the calibrate fixture `seed replay` scores
   0.03 instead of 1.00. Rule-1 anchor count: 10, all hold.
2. **Amplitude design = straddle empirical SNR, not formal-error SNR.**
   First planting (0.15-0.8 flux) was trivially visible to max|z| (AP
   0.78 cold - the goal-1 cold-solve trap); retuned (0.05-0.35) it sank
   *below* the 0.21 mag empirical scatter (ceiling ~0.55 even for a hand
   matched filter). Final mix (flare 0.25-1.0, transit 0.25-0.6, eclipse
   0.15-0.45, step 0.10-0.28 flux) puts single-epoch hypotheses near
   detectability and stacked hypotheses (eclipse/step) a few sigma above
   - a realistic mixed-difficulty band.
3. **A `_plant_one` column bug faked the whole early probe table** (it
   wrote to the errs slot, not mags): "step-rev AP 0.87" was an
   error-column artifact. Caught by instrumenting before/after stats
   inside the real planting loop (monkeypatch), not by eyeballing.
   Anchor lesson: always replay a planted curve end-to-end once.
4. **Reachable band measured:** naive single stats 0.43-0.62;
   hand reference v3 (residualize range+skew against a linear null model
   fit on the CLEAN train pool - "excess variability relative to
   character") = 0.6865 raw through the sandbox; pass bar AP_PASS 0.7000
   (reference normalizes to 0.93, honoring the goal-1 reference>=0.90 rule).
   Smoke 1 cold drafts: 0.2203 / 0.1278 / no-fence (raw 0.544/0.525) -
   a full night of gradient below the bar, none of it cold-solvable.
5. persist.py detaching: background shells that die take their stdout
   with them (block-buffered logs stop mid-run and orphaned loops look
   "stuck"); run long jobs `setsid nohup stdbuf -oL` and watch with
   `kill -0 PID` (pgrep -f self-matches watchers).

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
