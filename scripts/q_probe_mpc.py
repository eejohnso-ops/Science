#!/usr/bin/env python3
"""Q4 feasibility probe: asteroid observation-to-orbit linkage (MPC).

Candidate open ranking problem: given an unlinked observation, rank known
orbits by likelihood of match - real labels (confirmed linkages), an open
astronomy problem, tiny stdlib endpoints. This probe only checks what is
fetchable and what a labeled slice would look like; no ruler is built.
Exit 0 = probe completed (negative verdict fine); nonzero = probe failed.
"""
import urllib.request

CANDS = [
    ("MPC home", "https://minorplanetcenter.net/"),
    ("MPC MPC file sample (ObsCode)", "https://minorplanetcenter.net//iau/lists/MPCodeFile-2024.txt"),
    ("MPC MPOs feed (needs auth?)", "https://www.minorplanetcenter.net/cgi-bin/feeds/mpc_mpos.xml"),
    ("JPL Small-Body search API", "https://ssd-api.jpl.nasa.gov/sbdb.api?spar=2020&count=5"),
    ("JPL SBQuery (observability)", "https://ssd.jpl.nasa.gov/api/horizons.api?format=text&COMMAND='Ceres'&EPHEM_TYPE=ELEMENTS"),
    ("Astroquery static MPCORB mirror", "https://www.minorplanetcenter.net/iau/MPCORB/MPCORB.DAT.gz"),
]


def probe(name, url):
    req = urllib.request.Request(url, headers={"User-Agent": "loop-kit ruler probe"})
    try:
        with urllib.request.urlopen(req, timeout=45) as r:
            body = r.read(4000)
        print(f"{name}: HTTP {r.status}, first bytes {body[:120]!r}")
    except Exception as e:
        print(f"{name}: FAILED {str(e)[:160]}")


if __name__ == "__main__":
    for n, u in CANDS:
        probe(n, u)
