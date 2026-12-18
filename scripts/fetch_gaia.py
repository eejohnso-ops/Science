#!/usr/bin/env python3
"""Fetch goal-2 data: real Gaia DR1 variable-star epoch photometry (light
curves) from the ESA Gaia TAP service (no auth; one-shot download).

Source of record: gaiadr1.phot_variable_time_series_gfov (per-epoch G mag,
flux and flux error for ~3.2k DR1 variability-analysis candidate sources)
plus ..._statistical_parameters (used only for pre-filtering epoch counts;
these summary stats are NEVER handed to the artifact).

Writes (gitignored data/ dir, like the HTRU2 download):
  data/gaia/params.csv   source_id,num_observations_processed,mean,std_dev,
                         time_duration,abbe
  data/gaia/series.csv   source_id,observation_time,g_magnitude,g_flux,
                         g_flux_error,rejected_by_variability_processing
  data/gaia/MANIFEST     md5 + provenance (query text, fetch date)

Resumable: series.csv chunks are appended per source_id batch; rerunning
skips batches already present.
"""
import csv
import hashlib
import pathlib
import time
import urllib.parse
import urllib.request

TAP = "https://gea.esac.esa.int/tap-server/tap/sync"
OUT = pathlib.Path(__file__).resolve().parent.parent / "data" / "gaia"
BATCH = 40  # source_ids per series query

PARAMS_Q = ("SELECT source_id, num_observations_processed, mean, std_dev, "
            "time_duration, abbe FROM "
            "gaiadr1.phot_variable_time_series_gfov_statistical_parameters "
            "WHERE num_observations_processed >= 25")


def tap(query, maxrows=200000):
    data = urllib.parse.urlencode({
        "REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv",
        "MAXROWS": maxrows, "QUERY": query}).encode()
    req = urllib.request.Request(TAP, data=data)
    with urllib.request.urlopen(req, timeout=300) as r:
        text = r.read().decode("utf-8", "replace")
    if "QUERY_STATUS" in text and "ERROR" in text.split("QUERY_STATUS", 1)[1][:20]:
        raise RuntimeError("TAP error: " + text[:400])
    return text


def fetch_params():
    text = tap(PARAMS_Q)
    rows = list(csv.DictReader(text.splitlines()))
    p = OUT / "params.csv"
    with p.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["source_id", "num_observations_processed", "mean",
                    "std_dev", "time_duration", "abbe"])
        for r in rows:
            w.writerow([r["source_id"], r["num_observations_processed"],
                        r["mean"], r["std_dev"], r["time_duration"], r["abbe"]])
    print(f"params: {len(rows)} sources -> {p}")
    return [r["source_id"] for r in rows]


def fetch_series(ids):
    path = OUT / "series.csv"
    have = set()
    if path.exists():
        with path.open() as f:
            have = {r["source_id"] for r in csv.DictReader(f)}
    todo = [i for i in ids if i not in have]
    print(f"series: {len(have)} sources cached, {len(todo)} to fetch")
    header = ["source_id", "observation_time", "g_magnitude", "g_flux",
              "g_flux_error", "rejected_by_variability_processing"]
    write_header = not path.exists()
    with path.open("a", newline="") as f:
        w = csv.writer(f)
        if write_header:
            w.writerow(header)
        for k in range(0, len(todo), BATCH):
            chunk = todo[k:k + BATCH]
            q = ("SELECT source_id, observation_time, g_magnitude, g_flux, "
                 "g_flux_error, rejected_by_variability_processing FROM "
                 "gaiadr1.phot_variable_time_series_gfov WHERE source_id IN ("
                 + ",".join(chunk) + ")")
            text = tap(q)
            rows = list(csv.DictReader(text.splitlines()))
            for r in rows:
                w.writerow([r[c] for c in header])
            print(f"  batch {k // BATCH + 1}: +{len(rows)} rows "
                  f"({len(chunk)} ids)", flush=True)
            time.sleep(0.5)  # be polite to the archive


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ids = fetch_params()
    fetch_series(ids)
    lines = []
    for name in ("params.csv", "series.csv"):
        h = hashlib.md5((OUT / name).read_bytes()).hexdigest()
        lines.append(f"{h}  {name}")
    (OUT / "MANIFEST").write_text(
        "fetched " + time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()) + "\n"
        "source: Gaia TAP " + TAP + " (gaiadr1.phot_variable_time_series_gfov)\n"
        + "\n".join(lines) + "\n")
    print("MANIFEST written")


if __name__ == "__main__":
    main()
