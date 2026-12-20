#!/usr/bin/env python3
"""Harness-sweep DRIVER (glue for the pre-registered matrix, 2026-12-20).

Sets the 3090 engine's `parallel` in config/strata-qwen4-3090.json,
restarts llm-serve-qwen4-3090 (NOPASSWD sudo disclosed), waits for
/v1/models, then runs every (branches, grade-parallel, nice) cell of
the locked matrix at that engine setting via scripts/harness_sweep.py.

Engine parallel 2/3 are disclosed DEVIATIONS on a research trial unit
(the service normally runs parallel:1); the driver restores parallel:1
and restarts once at the end. No scored ladder asks anywhere near here.
"""
import itertools
import json
import pathlib
import subprocess
import sys
import time
import urllib.request

CFG = pathlib.Path("/home/eejohnso/Projects/llm-serve/config/strata-qwen4-3090.json")
URL = "http://100.78.20.80:8105"
OUT = pathlib.Path("/home/eejohnso/Projects/Science/results/harness-sweep-results.jsonl")
CELL_ASKS = 12   # calibration asks per cell (matrix axes themselves are locked)


def set_parallel(p: int):
    cfg = json.loads(CFG.read_text())
    if cfg.get("parallel") != p:
        cfg["parallel"] = p
        CFG.write_text(json.dumps(cfg, indent=1) + "\n")


def restart_engine(wait_s: int = 600) -> bool:
    subprocess.run(["sudo", "-n", "systemctl", "restart",
                    "llm-serve-qwen4-3090"], check=True)
    t0 = time.time()
    while time.time() - t0 < wait_s:
        time.sleep(10)
        try:
            d = json.loads(urllib.request.urlopen(
                URL + "/v1/models", timeout=5).read())
            if any("qwen4-35b-a3b" == m.get("id") for m in d.get("data", [])):
                return True
        except Exception:
            pass
    return False


def main():
    for ep, br, gp, ni in itertools.product((1, 2, 3), (3, 4, 6), (1, 3), (19, 0)):
        label = f"p{ep}_b{br}_gp{gp}_n{ni}"
        print(f"== cell {label}", flush=True)
        set_parallel(ep)
        if not restart_engine():
            print(json.dumps({"label": label, "error": "engine restart timeout"}),
                  flush=True)
            continue
        r = subprocess.run(
            [sys.executable, "scripts/harness_sweep.py", "--url", URL,
             "--branches", str(br), "--grade-parallel", str(gp),
             "--nice", str(ni), "--asks", str(CELL_ASKS),
             "--label", label, "--engine-parallel", str(ep)],
            cwd="/home/eejohnso/Projects/Science",
            capture_output=True, text=True, timeout=2700)
        line = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else \
            json.dumps({"label": label, "error": (r.stderr or "")[-300:]})
        print(line, flush=True)
        with OUT.open("a") as f:
            f.write(line + "\n")
    # restore house config
    set_parallel(1)
    restart_engine()
    print("== sweep done, engine restored to parallel:1", flush=True)


if __name__ == "__main__":
    main()
