#!/usr/bin/env python3
"""Harness-sweep cell runner (pre-registered 2026-12-20; throughput-only,
no scored ladder asks). Runs ONE cell: tiny generation task through the
real persist loop at a given (branches, grade-parallel, nice) config and
measures ask/hour + engine latency, on an engine whose `parallel` is
set externally (llm-serve config) before each cell.

usage: python3 scripts/harness_sweep.py --url URL --branches 3 \
        --grade-parallel 1 --nice 19 --asks 15 --label 'p1_b3_gp1_n19'

The task is trivial on purpose (emit a 3-line file; verifier sleeps a
fixed 6 s then prints a constant SCORE): we measure PIPELINE
throughput, not science. Nothing here touches scored goals.
"""
import argparse
import json
import os
import pathlib
import subprocess
import sys
import time
import urllib.request

LOOPKIT = "/home/eejohnso/Projects/loop-kit/persist.py"
SEED = ("Task: reply with exactly one fenced block containing a python "
        "file that defines `def rank(train, test): return list(range("
        "len(test)))`. Nothing else.\n")
VERIFIER = ('import time\n'
            'time.sleep(6)\n'
            'print("harness-sweep probe"); print("SCORE: 0.50")\n'
            'raise SystemExit(1)\n')


def make_goal(dirp: pathlib.Path):
    dirp.mkdir(parents=True, exist_ok=True)
    (dirp / "checks").mkdir(exist_ok=True)
    (dirp / "seed.md").write_text(SEED)
    (dirp / "checks" / "verify.py").write_text(VERIFIER)
    (dirp / "goal.json").write_text(json.dumps({
        "objective": "harness-sweep probe (NOT a scored ladder ask): "
                     "emit a trivial rank(); measures pipeline throughput",
        "prompt_file": "seed.md", "target_file": "rank.py",
        "verifier": {"cmd": ["python3", str((dirp / "checks" / "verify.py").resolve())],
                     "timeout_s": 60},
        "model": "qwen4-35b-a3b",
        "sampling": {"temperature": 1.0},
        "budget": {"wall_s": 3600, "iterations": 200, "output_tokens": 20000,
                   "context_tokens": 30000},
        "stop": {"plateau_after": 50},
        "branch": {"reseed_after": 99, "nudge_after": 99,
                   "diverse_retire": False, "elite_reseed": False,
                   "ticket_floor": 2},
    }, indent=2))


def latency_probe(url, n=4):
    out = []
    for _ in range(n):
        body = json.dumps({"model": "qwen4-35b-a3b",
                           "messages": [{"role": "user",
                                         "content": "Reply with one word: ping"}],
                           "max_tokens": 4, "temperature": 0.0}).encode()
        req = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions",
                                     data=body,
                                     headers={"Content-Type": "application/json"})
        t0 = time.perf_counter()
        try:
            urllib.request.urlopen(req, timeout=120).read()
            out.append(round(time.perf_counter() - t0, 2))
        except Exception:
            out.append(None)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--branches", type=int, default=3)
    ap.add_argument("--grade-parallel", type=int, default=1)
    ap.add_argument("--nice", type=int, default=19)
    ap.add_argument("--asks", type=int, default=15)
    ap.add_argument("--label", default="cell")
    ap.add_argument("--engine-parallel", type=int, default=1,
                    help="label only: the engine's parallel knob is set "
                         "externally (llm-serve config) before each cell")
    a = ap.parse_args()

    gdir = pathlib.Path(f"/tmp/opencode/sweep/{a.label}")
    make_goal(gdir)
    before = latency_probe(a.url)
    cmd = [sys.executable, LOOPKIT, "--goal", str(gdir / "goal.json"),
           "--url", a.url, "--branches", str(a.branches)]
    if a.grade_parallel > 1:
        cmd += ["--grade-parallel", str(a.grade_parallel)]
    t0 = time.perf_counter()

    def preexec():
        os.nice(a.nice)

    p = subprocess.Popen(cmd, stdout=subprocess.DEVNULL,
                         stderr=subprocess.STDOUT, preexec_fn=preexec)
    # stop after the target number of asks: watch the run rows via a
    # bounded sleep-then-terminate (rows counted from the transcript)
    deadline = t0 + 2400
    nrow = 0
    while time.perf_counter() < deadline:
        time.sleep(15)
        tr = gdir / "transcript.jsonl"
        try:
            data = json.loads(tr.read_text())
            nrow = sum(len(br.get("messages", [])) for br in data.get("branches", []))
            nask = sum(1 for br in data.get("branches", [])
                       for m in br.get("messages", [])
                       if m.get("role") == "assistant")
        except Exception:
            nask = 0
        if nask >= a.asks:
            break
    p.terminate()
    p.wait(timeout=30)
    dt = time.perf_counter() - t0
    after = latency_probe(a.url)
    print(json.dumps({"label": a.label, "engine_parallel": a.engine_parallel,
                      "asks": nask, "seconds": round(dt, 1),
                      "asks_per_hour": round(nask / dt * 3600, 1),
                      "latency_before_s": before, "latency_after_s": after}))


if __name__ == "__main__":
    main()
