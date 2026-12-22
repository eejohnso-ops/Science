#!/usr/bin/env python3
"""Q6: fetch a labeled Gaia DR3 variability slice for ruler-feasibility ladder.

What q3 v2 proved reachable (FINDINGS 2026-12-22): vari_summary = 11.75M
sources with per-band variability statistics and in_vari_* class-membership
flags. This item harvests a REPRODUCIBLE slice: 80,000 sources (deterministic
ORDER BY source_id), saved as TSV with an md5-pinned MANIFEST - the same
discipline as data/dr16q/.

No ruler decisions here; the ceiling-ladder build (and which class-ranking
task the ruler asks) comes after inspecting the slice.

ESAC TAP async protocol: POST /async (REQUEST=doQuery LANG=ADQL PHASE=RUN
FORMAT=TSV) -> poll job status URL -> fetch result. 503s are transient: retry.
"""
import hashlib
import pathlib
import time
import urllib.parse
import urllib.request

TAP = "https://gea.esac.esa.int/tap-server/tap"
OUT = pathlib.Path(__file__).resolve().parent.parent / "data" / "gaia_vari"
# NOTE (learned 2026-12-22): this ESAC mirror's TAP_SCHEMA has NO plain
# gaiadr3.photometry table - but vari_summary is SELF-CONTAINED for a ruler:
# ~17 per-band variability statistics x 3 G/BP/RP bands (range, std, stetson,
# abbe, kurtosis...) as FEATURES + in_vari_* class-membership flags as LABELS.
# Single-table harvest, fully deterministic.
ADQL = """
SELECT TOP 80000 *
FROM gaiadr3.vari_summary
WHERE num_selected_g_fov > 50
ORDER BY source_id
"""


def post(url, data, timeout=120):
    req = urllib.request.Request(url, data=data,
                                 headers={"User-Agent": "loop-kit ruler harvest"})
    return urllib.request.urlopen(req, timeout=timeout)


def run_async():
    form = urllib.parse.urlencode({"REQUEST": "doQuery", "LANG": "ADQL", "PHASE": "RUN",
                                   "FORMAT": "TSV", "EXECUTIONDURATION": "3600",
                                   "QUERY": ADQL}).encode()
    r = post(TAP + "/async", form, 60)
    body = r.read().decode("utf-8", "replace")
    # ESAC answers with UWS XML: <uws:jobId><![CDATA[uuid]]></uws:jobId>;
    # job URL is TAP/async/<id>. (default executionDuration is 60 s - too short here)
    import re
    m = re.search(r"<uws:jobId>\s*(?:<!\[CDATA\[)?([0-9A-Za-z\-]+)", body)
    if not m:
        raise RuntimeError("no jobId in async response: " + body[:400])
    return f"{TAP}/async/{m.group(1)}"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    url = run_async()
    print("job:", url)
    phase = None
    for _ in range(120):                       # up to ~40 min
        time.sleep(20)
        try:
            body = urllib.request.urlopen(
                urllib.request.Request(url, headers={"User-Agent": "loop-kit ruler harvest"}),
                timeout=30).read().decode("utf-8", "replace")
        except Exception as e:
            print("poll error (retrying):", str(e)[:120])
            continue
        import re
        m = re.search(r"<uws:phase>([^<]+)</uws:phase>", body) or \
            re.search(r"JOB_STATE\s*=\s*(\w+)", body)
        phase = m.group(1) if m else "?"
        print("state:", phase)
        if phase == "COMPLETED":
            break
        if phase in ("FAILED", "ABORTED", "ERROR"):
            msg = re.search(r"<uws:message>([^<]+)", body)
            raise SystemExit(f"job {phase}: {(msg.group(1) if msg else body)[:300]}")
    if phase != "COMPLETED":
        raise SystemExit("job did not finish in window")
    body = None
    for suffix in ("/results/result", "?PHASE=RESULT"):
        for a in range(3):
            try:
                req = urllib.request.Request(url + suffix,
                                             headers={"User-Agent": "loop-kit ruler harvest"})
                body = urllib.request.urlopen(req, timeout=300).read()
                break
            except Exception as e:
                print("result fetch retry:", url + suffix, str(e)[:120])
                time.sleep(30)
        if body:
            break
    if not body:
        raise SystemExit("could not fetch job result")
    f = OUT / "slice80k.tsv"
    f.write_bytes(body)
    md5 = hashlib.md5(body).hexdigest()
    n = body.decode("utf-8", "replace").count("\n")
    n -= sum(1 for l in body.decode("utf-8", "replace").splitlines() if "\t" not in l)
    n -= 1  # minus the column header line
    (OUT / "MANIFEST").write_text(
        f"slice80k.tsv  rows={n - 1}  md5={md5}\n"
        f"fetched {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} via ESAC async TAP\n"
        "query: gaiadr3.vari_summary, num_selected_g_fov>50, TOP 80000 ORDER BY source_id\n"
        "labels = in_vari_* class-membership flags (Gaia published classifications);\n"
        "features = per-band variability statistics (range/std/stetson/abbe/... x G,BP,RP)\n")
    print(f"wrote {f}: {n - 1} rows, md5 {md5}")


if __name__ == "__main__":
    main()
