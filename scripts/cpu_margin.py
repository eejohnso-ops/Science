#!/usr/bin/env python3
"""Flag champions that run close to the sandbox CPU limit (review request d).

A pass whose runtime sits near the pinned cpu_s ceiling is not a stable
result: champ12b grades at 112-118 CPU s against a 120 s limit (correction
23) - a 4-8 s margin that machine load alone can erase. This re-runs each
artifact through the pinned verifier's OWN sandbox (import the verify
module, call run_artifact) and reports CPU seconds and the fraction of
cpu_s. FLAG = >80% of the limit, per the standing rule.

Usage: python3 scripts/cpu_margin.py <verify.py> [--reps N] ARTIFACT [ARTIFACT...]
cpu_s is read from the verifier source (grep cpu_s=); override with --limit.
"""
import argparse
import importlib.util
import pathlib
import re
import resource
import tempfile

def load(path):
    spec = importlib.util.spec_from_file_location("v_" + pathlib.Path(path).stem, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("verify")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--limit", type=float, default=None)
    ap.add_argument("artifacts", nargs="+")
    a = ap.parse_args()
    src = pathlib.Path(a.verify).read_text()
    m = re.search(r"cpu_s\s*=\s*([\d.]+)", src)
    limit = a.limit or (float(m.group(1)) if m else None)
    if limit is None:
        raise SystemExit("no cpu_s= found in verifier; pass --limit")
    v = load(a.verify)
    train, test, _y = v.load_split()
    for art in a.artifacts:
        cpus = []
        for _ in range(a.reps):
            with tempfile.TemporaryDirectory() as d:
                p = pathlib.Path(d) / "rank.py"
                p.write_text(pathlib.Path(art).read_text())
                r0 = resource.getrusage(resource.RUSAGE_CHILDREN)
                v.run_artifact(p, train, test)
                r1 = resource.getrusage(resource.RUSAGE_CHILDREN)
                cpus.append((r1.ru_utime - r0.ru_utime) + (r1.ru_stime - r0.ru_stime))
        frac = max(cpus) / limit
        flag = "  FLAG >80%" if frac > 0.80 else ""
        print("%-46s cpu %.0f-%.0f s of %.0f  = %.0f%%%s"
              % (pathlib.Path(art).name, min(cpus), max(cpus), limit, frac * 100, flag))

if __name__ == "__main__":
    main()
