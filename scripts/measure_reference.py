#!/usr/bin/env python3
"""Measure the hand reference's raw AP through the FULL sandbox path.

Prints raw AP / prevalence so verify.py's AP_REF can be baked, then
scripts/calibrate.py demonstrates the anchors.
"""
import pathlib
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
VERIFY = ROOT / "goals/pulsar-rank/checks/verify.py"
REF = ROOT / "reference/reference_rank.py"


def main():
    with tempfile.TemporaryDirectory() as td:
        tdp = pathlib.Path(td)
        (tdp / "rank.py").write_text(REF.read_text(encoding="utf-8"), encoding="utf-8")
        p = subprocess.run([sys.executable, str(VERIFY.resolve())],
                           cwd=td, capture_output=True, text=True, timeout=600)
        print(p.stdout.strip())
        if p.stderr.strip():
            print("stderr:", p.stderr.strip())
        print(f"exit: {p.returncode}")


if __name__ == "__main__":
    main()
