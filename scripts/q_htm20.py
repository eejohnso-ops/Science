#!/usr/bin/env python3
"""HTM level-20 lookup (pure numpy, ported from the Szalay et al. 2007 scheme
as implemented in rubin_scheduler.utils.htm_module) + end-to-end verification
of the Gaia-xmatch -> MAST-PS1 objid reconstruction:

  objid = htm20id * 2**31 + clean_panstarrs1_oid

Test: LPV source 154863636444160 (ra 45.8044, dec 0.9056 from MAST
gaia_source) has clean_panstarrs1_oid 974654401 in panstarrs1_best_neighbour.
If the reconstructed objid exists in MAST ps1dr2 and its rastack/decstack sit
on the Gaia position, the cross-survey ruler pipeline is unlocked.
"""
import urllib.parse
import urllib.request

import numpy as np

# ---- base trixels (id, corners ccw) --------------------------------------
_C = [np.array(v, dtype=float) for v in (
    (1, 0, 0), (0, 1, 0), (-1, 0, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))]
BASE = {  # (htmid, [v0, v1, v2])
    8: (_C[0], _C[5], _C[1]),   # S0
    9: (_C[1], _C[5], _C[2]),   # S1
    10: (_C[2], _C[5], _C[3]),  # S2
    11: (_C[3], _C[5], _C[0]),  # S3
    12: (_C[0], _C[4], _C[3]),  # N0
    13: (_C[3], _C[4], _C[2]),  # N1
    14: (_C[2], _C[4], _C[1]),  # N2
    15: (_C[1], _C[4], _C[0]),  # N3
}


def _contains(corners, pt):
    v0, v1, v2 = corners
    return (np.dot(np.cross(v0, v1), pt) >= 0.0
            and np.dot(np.cross(v1, v2), pt) >= 0.0
            and np.dot(np.cross(v2, v0), pt) >= 0.0)


def _children(corners):
    v0, v1, v2 = corners
    n = lambda v: v / np.sqrt(np.dot(v, v))
    w0, w1, w2 = n(v1 + v2), n(v0 + v2), n(v0 + v1)
    return [(v0, w2, w1), (v1, w0, w2), (v2, w1, w0), (w0, w1, w2)]


def htm20(ra, dec):
    """Level-20 HTM id for one point (deg)."""
    r, d = np.radians(ra), np.radians(dec)
    pt = np.array([np.cos(d) * np.cos(r), np.cos(d) * np.sin(r), np.sin(d)])
    for hid, corners in BASE.items():
        if _contains(corners, pt):
            break
    else:
        raise ValueError("no base trixel")
    hid, cur = hid, corners
    for _level in range(1, 20):
        for k, ch in enumerate(_children(cur)):
            if _contains(ch, pt):
                hid = (hid << 2) + k
                cur = ch
                break
    return hid


def vot(url, adql):
    data = urllib.parse.urlencode({"REQUEST": "doQuery", "LANG": "ADQL",
                                   "QUERY": adql}).encode()
    body = urllib.request.urlopen(
        urllib.request.Request(url, data=data,
                               headers={"User-Agent": "loop-kit ruler probe"}),
        timeout=280).read().decode("utf-8", "replace")
    return body


def main():
    PS1 = "https://mast.stsci.edu/vo-tap/api/v0.1/ps1dr2/sync"
    ra, dec, oid = 45.80444471663241, 0.9055550811439633, 974654401
    h = htm20(ra, dec)
    objid = h * 2**31 + oid
    print(f"htm20={h}  objid={objid}")
    for tbl in ("meanobjectview", "stackobjectview"):
        b = vot(PS1, f"SELECT TOP 1 objid, rastack, decstack FROM dbo.{tbl} "
                     f"WHERE objid = {objid}")
        tds = [t for t in _tds(b)]
        print(tbl, "->", tds if tds else "NO ROW")


def _tds(body):
    import re
    return [re.sub(r"<[^>]*>", "", t) for t in
            re.findall(r"<TD[^>]*>[^<]*</TD>", body)]


if __name__ == "__main__":
    main()
