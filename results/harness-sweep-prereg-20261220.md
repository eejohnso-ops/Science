"""Harness-sweep pre-registration (2026-12-20, before ANY sweep ask).

Question: where is the parallelism sweet spot for the loop on this box
(48 cores, 750 GiB RAM, RTX 3090 engine + CMP program engine), and how
much CPU/RAM should the grading sandbox claim?

Discipline:
- NO loop-kit source edits while Night-10 arms run: their per-ask
  verify subprocesses re-import sandbox.py fresh, so a mid-run edit
  would change graded semantics mid-experiment. Patch drafted
  (night10 closeout) and applied only after both arms exit.
- The sweep is THROUGHPUT calibration: it carries no scored ladder ask
  and no bar (trivial verifier), so rule-1 bar calibration does not
  apply; all model calls are disclosed as harness probes.
- Knobs are FIXED as the matrix below before the first probe; results
  only choose goal-11's config, they never re-tune a scored night.

Matrix (3090 engine, replay + tiny real asks):
  engine parallel        {1, 2, 3}
  --branches             {3, 4, 6}
  --grade-parallel       {1, 3}
  persist nice           {19, 0}
Metrics per cell: asks/hour (real generations), grader wall per ask,
engine /metrics latency probe (5 timed completions/cell), cache reuse,
my-session subjective latency (one completion at cell start+end).

Resource philosophy being tested (user decision 2026-12-20, disclosed):
- RAM: GENEROUS. sandbox RLIMIT_AS 2 GiB -> 32 GiB for future goals.
  Tonight proved the two limits conflate: 'killed, most likely CPU or
  memory' punished arm W without saying which. RAM exhaustion is NOT
  sloppiness and must not masquerade as it.
- CPU: STRICT. cpu_s stays 240 in every scored goal. Compute sloppiness
  remains a real failure mode with teeth (arm W's timeout-zeroes are the
  evidence). We accelerate the PIPELINE (concurrent grading, priority,
  engine parallelism), never the per-artifact budget.
- nice: sandbox inherits nice 19 today; the cell {19 vs 0} decides how
  much priority grading takes from the engines, per the user rule:
  everything except what OS+containers need to stay alive.
- kill-reason granularity in sandbox.py (SIGXCPU vs SIGKILL vs
  MemoryError) lands as a loop-kit commit + NEW pin tag; historical
  pins untouched.

Sweet spot is defined as: max asks/hour subject to (a) engine latency
probe < 2x unloaded baseline, (b) my-session completions stay
responsive, (c) no OOM/kill attributable to the harness itself.
"""
