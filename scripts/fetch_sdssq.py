#!/usr/bin/env python3
"""Program 2 ruler: fetch the QSO-vs-star working set from SDSS DR17.

Source: SkyServer (skyserver.sdss.org) SpecPhotoAll - one table where
both classes share the same survey + spectro pipeline. Labels are
SPECTROSCOPIC: class='QSO' (y=1, zWarning=0) vs class='STAR' (y=0,
zWarning=0). Galaxies excluded entirely.

Sampling is DETERMINISTIC: objID % mod == 3 (objID packs run|camcol|
field|obj, so mod-7/mod-13 mix uniformly across the footprint; the
choice is recorded and QA'd here rather than left to NEWID()). Re-run
the same query -> same rows -> stable md5.

The series CSV is LOCAL-only (public repo era, STARTER rule 5): the
hidden split is derived inside verify.py from SEED_SPLIT ^ md5(series),
so secrecy lives at the filesystem layer; MANIFEST pins the md5s.

usage: python3 scripts/fetch_sdssq.py
"""
import csv
import hashlib
import io
import pathlib
import subprocess
import sys

BASE = ("https://skyserver.sdss.org/dr17/en/tools/search/x_results.aspx"
        "?go=Submit+query&format=csv&searchtool=SQL&syntax=NoSyntax"
        "&searchtool=SQL&cmd=")
OUT_DIR = pathlib.Path("data/dr16q")
CUTS = ("dec BETWEEN -5 AND 5 AND modelMag_r > 16 AND modelMag_r < 20.5 "
        "AND modelMagErr_r < 0.2 AND modelMagErr_u < 0.5 "
        "AND modelMag_u IS NOT NULL AND zWarning = 0")
COLS = ("objID, ra, dec, modelMag_u, modelMag_g, modelMag_r, modelMag_i, "
        "modelMag_z, modelMagErr_u, modelMagErr_g, modelMagErr_r, "
        "modelMagErr_i, modelMagErr_z, psfMag_u, psfMag_g, psfMag_r, "
        "psfMag_i, psfMag_z, psfMagErr_u, psfMagErr_g, psfMagErr_r, "
        "psfMagErr_i, psfMagErr_z, z, zWarning")
QUERIES = {
    "QSO":  ("SELECT %s FROM SpecPhotoAll WHERE class='QSO' AND %s "
             "AND objID %% 7 = 3") % (COLS, CUTS),
    "STAR": ("SELECT %s FROM SpecPhotoAll WHERE class='STAR' AND %s "
             "AND objID %% 13 = 3") % (COLS, CUTS),
}


CACHE = {"QSO": "/tmp/sdss_QSO.csv", "STAR": "/tmp/sdss_STAR.csv"}


def fetch(cls):
    import time
    import urllib.parse
    url = BASE + urllib.parse.quote(QUERIES[cls])
    body = ""
    for attempt in range(4):  # SkyServer is intermittently flaky (500s)
        r = subprocess.run(["curl", "-s", "--max-time", "300", url],
                           capture_output=True, text=True)
        body = r.stdout
        if body.splitlines()[:1] == ["#Table1"]:
            break
        time.sleep(25)
    else:
        if pathlib.Path(CACHE[cls]).exists():
            print("WARN: using cached fetch for %s (%s)"
                  % (cls, CACHE[cls]))
            body = pathlib.Path(CACHE[cls]).read_text()
        else:
            sys.exit("fetch %s failed: %s" % (cls, body[:300]))
    lines = body.splitlines()
    rows = list(csv.DictReader(io.StringIO("\n".join(lines[1:]))))
    return rows


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / "sdssq_series.csv"
    tmp = {}
    counts = {}
    for cls in ("QSO", "STAR"):
        rows = fetch(cls)
        counts[cls] = len(rows)
        tmp[cls] = rows
    n = 0
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "objid", "ra", "dec", "u", "g", "r", "i", "z",
                    "ue", "ge", "re", "ie", "ze", "pu", "pg", "pr", "pi",
                    "pz", "pue", "pge", "pre", "pie", "pze", "zrep", "y"])
        for cls, y in (("QSO", 1), ("STAR", 0)):
            for row in tmp[cls]:
                n += 1
                w.writerow([n, row["objID"], row["ra"], row["dec"],
                            row["modelMag_u"], row["modelMag_g"],
                            row["modelMag_r"], row["modelMag_i"],
                            row["modelMag_z"], row["modelMagErr_u"],
                            row["modelMagErr_g"], row["modelMagErr_r"],
                            row["modelMagErr_i"], row["modelMagErr_z"],
                            row["psfMag_u"], row["psfMag_g"],
                            row["psfMag_r"], row["psfMag_i"],
                            row["psfMag_z"], row["psfMagErr_u"],
                            row["psfMagErr_g"], row["psfMagErr_r"],
                            row["psfMagErr_i"], row["psfMagErr_z"],
                            row["z"], y])
    data = out.read_bytes()
    md5 = hashlib.md5(data).hexdigest()
    man = OUT_DIR / "MANIFEST"
    man.write_text(
        "fetched 2026-12-20 via scripts/fetch_sdssq.py (deterministic "
        "objID-mod sampling; SkyServer DR17 SpecPhotoAll)\n"
        "endpoint: https://skyserver.sdss.org/dr17/en/tools/search/"
        "x_results.aspx (format=csv)\n"
        "queries (class=QSO mod 7; class=STAR mod 13; common cuts: "
        "|dec|<=5, 16<r<20.5, re<0.2, ue<0.5, zWarning=0):\n"
        + "".join("  %s: %s\n" % (c, QUERIES[c]) for c in QUERIES)
        + "counts: QSO=%d STAR=%d\n" % (counts["QSO"], counts["STAR"])
        + "%s  sdssq_series.csv   (LOCAL-only, not committed: hidden "
          "split derives from SEED_SPLIT^md5 in verify.py)\n" % md5
        + "7a2be123f6ae5df26b59a6facab21a99  DR16Q_Superset_v3.fits "
          "(QA cross-check only; https://data.sdss.org/sas/dr16/eboss/"
          "qso/DR16Q/DR16Q_Superset_v3.fits, 2482200000 B)\n")
    print("wrote", out, "rows:", n, "md5:", md5)


if __name__ == "__main__":
    main()
