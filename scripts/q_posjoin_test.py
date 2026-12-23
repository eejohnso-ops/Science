#!/usr/bin/env python3
"""Q16: restricted positional-join feasibility test (2026-12-23).

All hosted external catalogs except LAMOST lack a Gaia key column
(checked: ravedr6/ravedr5_dr5/tmass_xsc/apassdr9/galex_ais/sdssdr13 -
no source_id). A full-sky positional join against 0.5-1.9B-row tables is
delusional; a REGION-RESTRICTED one (stripe-ish box, ~1100 deg2) lets
the archive's HEALPix indices do the work. This is a COUNT-only probe:
if the join delivers >= 20k LPVs with SDSS photometry, a harvest +
ladder follows (label = Gaia LPV flag; features = SDSS ugriz psf
mags/errors + probpsf/type - cross-instrument per the death-pattern
rule). Zero scored asks consumed; verdict in results/xsurvey/probe.md
appendix (appended by the follow-up, this script prints + saves count).
"""
import pathlib
import re
import sys
import time
import urllib.request

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import q_gaia_slice

ADQL_COUNT = (
    "SELECT COUNT(*) AS n FROM gaiadr3.vari_long_period_variable v "
    "JOIN external.sdssdr13_photoprimary e "
    "ON 1=CONTAINS(POINT('ICRS', v.ra, v.dec), POINT('ICRS', e.ra, e.dec)) "
    "WHERE v.ra BETWEEN 20 AND 60 AND v.dec BETWEEN -20 AND 0"
)
OUT = pathlib.Path(__file__).resolve().parent.parent / "results" / "xsurvey"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    q_gaia_slice.ADQL = ADQL_COUNT
    url = q_gaia_slice.run_async()
    print("job:", url, flush=True)
    phase = None
    for _ in range(120):
        time.sleep(20)
        try:
            body = urllib.request.urlopen(
                urllib.request.Request(url, headers={"User-Agent": "loop-kit ruler probe"}),
                timeout=30).read().decode("utf-8", "replace")
        except Exception as e:
            print("poll error (retry):", str(e)[:120], flush=True)
            continue
        m = re.search(r"<uws:phase>([^<]+)</uws:phase>", body)
        phase = m.group(1) if m else "?"
        print("state:", phase, flush=True)
        if phase == "COMPLETED":
            break
        if phase in ("FAILED", "ABORTED", "ERROR"):
            print(body[:400], flush=True)
            raise SystemExit("job " + phase)
    if phase != "COMPLETED":
        raise SystemExit("no completion in window")
    res = urllib.request.urlopen(
        urllib.request.Request(url + "/results/result",
                               headers={"User-Agent": "loop-kit ruler probe"}),
        timeout=120).read().decode("utf-8", "replace")
    nums = [l.split("\t")[0] for l in res.splitlines() if l.strip().isdigit()]
    print("LPV x SDSS13 in box (ra 20-60, dec -20..0):", nums, flush=True)
    (OUT / "posjoin_count.txt").write_text(str(nums))


if __name__ == "__main__":
    main()
