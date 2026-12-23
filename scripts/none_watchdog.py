#!/usr/bin/env python3
"""None-storm watchdog (declared in the GAIA-PS1-3 pre-registration).

loop-kit is pinned and must not be modified: its branch logic reacts to
SCORED failures only, so a run whose engine stops returning parseable
artifacts (score None, asks 6-55 of gaia-ps1-2) rides invisibly. This
watchdog lives OUTSIDE the pinned harness: it tails the run log, counts
CONSECUTIVE trailing "score None" ask lines, and at THRESHOLD kills the
persist process (the launcher's run.done marker then records the exit).
Kill discipline: pid from the exact persist cmdline (pgrep would
self-match this watchdog's own args - we match on the goal path string
that only the persist cmdline contains).

usage: none_watchdog.py goals/<name> [threshold=15] [poll_s=60]
exits 0 if the run finished on its own first; 3 if it fired the kill.
"""
import pathlib
import re
import subprocess
import sys
import time

goal = pathlib.Path(sys.argv[1])
THRESH = int(sys.argv[2]) if len(sys.argv) > 2 else 15
POLL = int(sys.argv[3]) if len(sys.argv) > 3 else 60
RUNLOG = goal / "run.log"
DONE = goal / "run.done"
pat = re.compile(r"^\s*\d+ (?:fail|pass) score (\S+)")


def trailing_nones(lines):
    n = 0
    for ln in reversed(lines):
        m = pat.match(ln)
        if not m:
            continue
        if m.group(1) == "None":
            n += 1
        else:
            break
    return n


while True:
    if DONE.exists():
        print("watchdog: run.done exists, exiting clean", flush=True)
        sys.exit(0)
    if RUNLOG.exists():
        lines = RUNLOG.read_text(errors="replace").splitlines()
        n = trailing_nones(lines)
        if n >= THRESH:
            key = f"persist.py --goal {goal}/goal.json"
            out = subprocess.run(["pgrep", "-f", key],
                                 capture_output=True, text=True).stdout.split()
            print(f"watchdog: {n} consecutive score-None asks; "
                  f"killing persist pids {out}", flush=True)
            for pid in out:
                try:
                    if int(pid) != __import__("os").getpid():
                        subprocess.run(["kill", pid])
                except (ValueError, ProcessLookupError):
                    pass
            sys.exit(3)
    time.sleep(POLL)
