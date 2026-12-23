#!/usr/bin/env python3
"""Q15: cross-survey ruler feasibility probe (2026-12-22).

Both closed rulers died by label provenance: Gaia LPV (labels AND features
from the same variability pipeline -> feature ceiling ~0.93) and sdssq
(labels=spectra, features=photometry -> mined to label-noise residue).
The pattern: headroom lives BETWEEN instruments. Probe what cross-match
material ESAC TAP hosts so a new ruler needs zero new servers:

A) TAP_SCHEMA inventory: which external catalogs does the Gaia archive
   host (gaiadr3.external.* and friends)?
B) row counts for the variability/asteroseismology tables (label side).
C) join cardinalities for the promising label x feature pairings
   (asteroseismic giants x apogee; vari flags x allwise/panstarrs...).
No data leaves the box beyond counts; results in results/xsurvey/probe.md.
"""
import pathlib
import time
import urllib.parse
import urllib.request

TAP = "http://gaia.ari.uni-heidelberg.esa/gatap/data?"  # ESAC alias that worked
TAP = "https://gea.esac.esa.int/tap-server/tap/sync"
OUT = pathlib.Path(__file__).resolve().parent.parent / "results" / "xsurvey"


def adql(q, tries=4):
    data = urllib.parse.urlencode({"REQUEST": "doQuery", "LANG": "ADQL",
                                   "FORMAT": "TSV", "MAXREC": "2000",
                                   "QUERY": q}).encode()
    for k in range(tries):
        try:
            req = urllib.request.Request(TAP, data=data,
                                         headers={"User-Agent": "loop-kit ruler probe"})
            body = urllib.request.urlopen(req, timeout=180).read().decode("utf-8", "replace")
            if body.lstrip().startswith("<?xml") and "error" in body[:2000].lower():
                raise RuntimeError(body[:300])
            return body
        except Exception as e:
            print("  retry", k, str(e)[:140], flush=True)
            time.sleep(15 * (k + 1))
    raise SystemExit("adql failed: " + q[:120])


def rows(body):
    lines = [l for l in body.splitlines() if "\t" in l or (l and not l.startswith("#"))]
    # TSV results have metadata preamble; first tabbed line is the header
    t = [l for l in body.splitlines() if "\t" in l]
    return t[0].split("\t"), [l.split("\t") for l in t[1:]]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    md = ["# Cross-survey ruler feasibility probe (2026-12-22)\n"]

    # A) hosted external catalogs
    print("A) external schema inventory", flush=True)
    body = adql("SELECT table_name FROM TAP_SCHEMA.tables "
                "WHERE schema_name = 'external' ORDER BY table_name")
    _, ext = rows(body)
    names = [r[0] for r in ext]
    md.append(f"## A) external catalogs hosted: {len(names)}")
    interesting = [n for n in names if any(k in n.lower() for k in
                 ("apogee", "apstar", "wise", "panstarrs", "sdss", "kepler",
                  "tess", "asas", "otrs", "a2ls", "lamost", "moffat", "sn",
                  "supernova", "galah", "k2", "plato", "rubin", "ztf"))]
    md.append("keyword-relevant: " + ", ".join(interesting) + "\n")

    # B) label-side variability/asteroseismology tables and counts
    print("B) label-side counts", flush=True)
    counts = {}
    for t in ("vari_summary", "vari_asteroseismology", "vari_short_time_series",
              "vari_microlensing_candidates", "vari_dsph", "vari_cepheid"):
        try:
            b = adql(f"SELECT COUNT(*) AS n FROM gaiadr3.{t}")
            _, rr = rows(b)
            counts[t] = rr[0][0]
        except SystemExit:
            counts[t] = "ERR"
    md.append("## B) label-side table counts")
    for t, n in counts.items():
        md.append(f"- gaiadr3.{t}: {n}")

    # C) join cardinalities (label x other-instrument features)
    print("C) join cardinalities", flush=True)
    joins = []

    def one(label, q):
        try:
            b = adql(q)
            _, rr = rows(b)
            joins.append((label, rr[0][0]))
            print("  ", label, "=", rr[0][0], flush=True)
        except SystemExit:
            joins.append((label, "ERR"))

    # asteroseismic giants x APOGEE spectra (spectroscopy label-free features
    # vs photometric asteroseismology labels) - external table names guessed
    # from inventory; guarded with try (ERR means guess wrong, note + move on)
    if interesting:
        for n in interesting:
            if "apogee" in n.lower() or "apstar" in n.lower():
                one(f"astero x {n}",
                    f"SELECT COUNT(*) AS n FROM gaiadr3.vari_asteroseismology AS a "
                    f"JOIN external.{n} AS e ON a.source_id = e.source_id")
    # LPV flags x WISE (mid-IR amplitudes: independent instrument on the SAME
    # sources - the dust/shell signal photopic Gaia stats can't see)
    for n in interesting:
        if "allwise" in n.lower() or "unwise" in n.lower():
            one(f"vari_summary x {n} (count of LPV-joined)",
                f"SELECT COUNT(*) AS n FROM gaiadr3.vari_summary AS v "
                f"JOIN external.{n} AS w ON v.source_id = w.source_id "
                f"WHERE v.in_vari_long_period_variable = 1")
            break
    md.append("\n## C) join cardinalities")
    for l, n in joins:
        md.append(f"- {l}: {n}")

    md.append(f"\nGenerated {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}. "
              "Probe consumed ZERO scored asks and ZERO referee families.")
    (OUT / "probe.md").write_text("\n".join(md) + "\n")
    print("wrote", OUT / "probe.md")


if __name__ == "__main__":
    main()
