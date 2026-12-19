#!/usr/bin/env python3
"""Export the exact graded split (train/test source_ids + labels) for the
DR4 ruler, so reproduction no longer depends on byte-identical private
TAP fetches (external review 2026-12-19, finding 15).

Mirrors goals/rrlyrae-modes-dr4-fuse/checks/verify.py load_pool()/
load_split() logic exactly, but tags each pool entry with its source_id.
Writes data/gaia/split_source_ids_20261221.csv (committed).
"""
import hashlib
import pathlib
import random

GOAL = pathlib.Path(__file__).resolve().parents[1] / "goals/rrlyrae-modes-dr4-fuse/checks/verify.py"
import sys
sys.path.insert(0, str(GOAL.parent))
import importlib.util
spec = importlib.util.spec_from_file_location("fuse_verify", GOAL)
v = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v)  # safe: main() is guarded

# pool with sids (mirror of v.load_pool, keeping sid)
mode = {}
with v.MODES.open() as f:
    for r in v.csv_rows(f):
        pf, p1 = r["dr4_pf"].strip(), r["dr4_p1_o"].strip()
        if pf and p1:
            continue
        if pf:
            mode[r["dr1_source_id"]] = 0
        elif p1:
            mode[r["dr1_source_id"]] = 1
per = {}
with v.SERIES.open() as f:
    for r in v.csv_rows(f):
        if r["rejected_by_variability_processing"].strip().lower() == "true":
            continue
        try:
            flux = float(r["g_flux"]); ferr = float(r["g_flux_error"])
        except ValueError:
            continue
        if flux <= 0 or ferr <= 0:
            continue
        per.setdefault(r["source_id"], []).append(
            (float(r["observation_time"]), float(r["g_magnitude"]),
             1.0857 * ferr / flux))
pool = []
for sid in sorted(per):
    if sid not in mode:
        continue
    if len(per[sid]) >= v.MIN_EPOCHS:
        pool.append((sid, mode[sid]))

# split (mirror of v.load_split)
mix = int(hashlib.md5(v.SERIES.read_bytes()).hexdigest()[:12], 16)
ids = list(range(len(pool)))
rng = random.Random(v.SEED_SPLIT ^ mix)
rng.shuffle(ids)
half = len(ids) // 2
train_idx, test_idx = sorted(ids[:half]), sorted(ids[half:])

out = v.GOAL_DIR.parent.parent / "data/gaia/split_source_ids_20261221.csv"
lines = ["split,source_id,dr4_mode"]
for i in train_idx:
    lines.append(f"train,{pool[i][0]},{pool[i][1]}")
for i in test_idx:
    lines.append(f"test,{pool[i][0]},{pool[i][1]}")
out.write_text("\n".join(lines) + "\n")
print(f"wrote {out}: pool={len(pool)} train={len(train_idx)} test={len(test_idx)}")
# cross-check against the verifier's own split sizes/labels
train, test, y = v.load_split()
assert len(test) == len(test_idx) and sum(y) == sum(pool[i][1] for i in test_idx)
print("cross-check vs verify.load_split(): OK")
