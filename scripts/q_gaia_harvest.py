#!/usr/bin/env python3
"""Q9: harvest the Gaia DR3 vari_summary RULER slice (200k rows, md5-pinned).

q8 ladder verdict (FINDINGS queue closeout 2026-12-22): in_vari_long_period_-
variable one-vs-rest is the headroom candidate (boosted 0.9358 vs random
0.0169 vs logistic 0.1852); other families too hard for reference levels.
The 50k q6 slice proved the pipeline AND showed num_selected_g_fov>50 only
yields ~50k rows; the ruler instance needs more objects and NO filter bias.

Deterministic: TOP 200000 ... ORDER BY source_id, single table, no WHERE.
Saved with MANIFEST (md5, row count, exact query) like data/dr16q/.
Local-only (data/ gitignored, rule 5).
"""
import hashlib
import pathlib
import re
import time
import urllib.request

import sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import q_gaia_slice  # proven async UWS protocol (run_async reads module ADQL)

ADQL = ("SELECT TOP 200000 * FROM gaiadr3.vari_summary ORDER BY source_id")
OUT = pathlib.Path(__file__).resolve().parent.parent / "data" / "gaia_vari"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    q_gaia_slice.ADQL = ADQL
    url = q_gaia_slice.run_async()
    print("job:", url, flush=True)
    phase = None
    for _ in range(180):                        # up to ~60 min
        time.sleep(20)
        try:
            body = urllib.request.urlopen(
                urllib.request.Request(url, headers={"User-Agent": "loop-kit ruler harvest"}),
                timeout=30).read().decode("utf-8", "replace")
        except Exception as e:
            print("poll error (retrying):", str(e)[:120], flush=True)
            continue
        m = re.search(r"<uws:phase>([^<]+)</uws:phase>", body) or \
            re.search(r"JOB_STATE\s*=\s*(\w+)", body)
        phase = m.group(1) if m else "?"
        print("state:", phase, flush=True)
        if phase == "COMPLETED":
            break
        if phase in ("FAILED", "ABORTED", "ERROR"):
            raise SystemExit("job " + phase + ": " + body[:300])
    if phase != "COMPLETED":
        raise SystemExit("job did not finish in window")
    req = urllib.request.Request(url + "/results/result",
                                 headers={"User-Agent": "loop-kit ruler harvest"})
    body = urllib.request.urlopen(req, timeout=600).read()
    f = OUT / "ruler200k.tsv"
    f.write_bytes(body)
    md5 = hashlib.md5(body).hexdigest()
    text = body.decode("utf-8", "replace")
    n = sum(1 for l in text.splitlines() if "\t" in l) - 1
    entry = (f"\nruler200k.tsv  rows={n}  md5={md5}\n"
             f"fetched {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} via ESAC async TAP\n"
             f"query: {ADQL}\n"
             "labels = in_vari_* class-membership flags; features = per-band stats;\n"
             "no WHERE: the q6 slice's num_selected_g_fov>50 filter capped it at ~50k\n")
    mf = OUT / "MANIFEST"
    mf.write_text((mf.read_text() if mf.exists() else "") + entry)
    print(f"wrote {f}: {n} rows, md5 {md5}")


if __name__ == "__main__":
    main()
