#!/usr/bin/env python3
"""Inspect data/HTRU_2.csv: row count, field counts, label balance, feature ranges.

Stdlib-only. Note: the raw file uses CR-only line endings (wc -l reports 0);
Python text-mode universal newlines handle it transparently.
"""
import pathlib
import sys

CSV = pathlib.Path(__file__).resolve().parent.parent / "data" / "HTRU_2.csv"

raw = CSV.read_bytes()
print("raw bytes: %d  CR=%d  LF=%d" % (len(raw), raw.count(b"\r"), raw.count(b"\n")))

rows = []
with CSV.open(newline=None) as f:  # universal newlines: CR -> line break
    for line in f:
        line = line.strip()
        if not line:
            continue
        fields = line.split(",")
        rows.append(fields)

print(f"rows: {len(rows)}")
widths = {len(r) for r in rows}
print(f"distinct field counts: {widths}")

data = [[float(v) for v in r] for r in rows]
labels = [int(r[-1]) for r in data]
pos = sum(labels)
print(f"labels: positives={pos} negatives={len(labels) - pos} prevalence={pos / len(labels):.4f}")

names = ["IP:mean", "IP:std", "IP:kurt", "IP:skew", "DM:mean", "DM:std", "DM:kurt", "DM:skew"]
for j, name in enumerate(names):
    col = [r[j] for r in data]
    print(f"{name:9s} min={min(col):>14.4f} max={max(col):>14.4f}")
