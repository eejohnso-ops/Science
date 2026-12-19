#!/usr/bin/env python3
"""Label-stability study, step 1: referee the whole DR1 RR Lyrae pool
(2,488 stars, DR2-labeled) against the RR Lyrae tables of the next two
Gaia generations.

Chain (source_id schemes differ per release, so each hop goes through the
neighbourhood table of the newer release):
  pool dr2_source_id (from rrlyrae_modes.csv)
    -> gaiadr3.dr2_neighbourhood (dr2_source_id -> dr3_source_id)
       join gaiadr3.vari_rrlyrae
    -> gaiadr4.dr3_neighbourhood (dr3_source_id -> source_id=dr4)
       join gaiadr4.vari_rrlyrae
The dr3_neighbourhood table has no rank column, so all RR Lyrae neighbours
come back and the closest match (angular_distance) is chosen client-side.

Chunked IN-lists (CHUNK ids per TAP query), per-hop caches in
data/gaia/xm/ so reruns only pay for missing chunks. Output:
data/gaia/mode_crossmatch.csv, one row per pool star:
  dr1_source_id, dr2_source_id,
  dr3_source_id, dr3_pf, dr3_p1_o, dr3_pf_error, dr3_p1_o_error,
  dr4_source_id, dr4_pf, dr4_p1_o, dr4_pf_error, dr4_p1_o_error
(pf/p1_o blank = not in that release's RR Lyrae table.)
"""
import csv
import os
import time
import urllib.parse
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IN_CSV = os.path.join(ROOT, "data", "gaia", "rrlyrae_modes.csv")
XM_DIR = os.path.join(ROOT, "data", "gaia", "xm")
OUT_CSV = os.path.join(ROOT, "data", "gaia", "mode_crossmatch.csv")
TAP = "https://gea.esac.esa.int/tap-server/tap/sync"
CHUNK = 400


def tap(query, maxrows=100000):
    data = urllib.parse.urlencode({"REQUEST": "doQuery", "LANG": "ADQL",
                                   "FORMAT": "csv", "MAXROWS": maxrows,
                                   "QUERY": query}).encode()
    req = urllib.request.Request(TAP, data=data)
    last = None
    for attempt in range(4):
        try:
            return csv.DictReader(urllib.request.urlopen(req, timeout=600)
                                  .read().decode().splitlines())
        except urllib.error.HTTPError as e:
            last = e
            if e.code < 500:
                raise
            time.sleep(5 * (attempt + 1))
    raise last


def chunks(seq, n):
    for i in range(0, len(seq), n):
        yield seq[i:i + n]


def hop(cache, ids, query_for):
    """Run query_for(chunk) for every chunk not already cached; cache rows."""
    done = set()
    rows = []
    if os.path.exists(cache):
        with open(cache) as f:
            for r in csv.DictReader(f):
                rows.append(r)
                done.add(r["key"])
    todo = [i for i in ids if i not in done]
    for n, ch in enumerate(chunks(todo, CHUNK)):
        inlist = ",".join(ch)
        q = query_for(inlist)
        got = list(tap(q))
        for r in got:
            rows.append(r)
            done.add(r["key"])
        with open(cache, "w", newline="") as f:
            if rows:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)
        print("  %s: chunk %d -> %d rows (cached %d/%d)"
              % (os.path.basename(cache), n, len(got), len(done), len(ids)),
              flush=True)
    return rows


def main():
    os.makedirs(XM_DIR, exist_ok=True)
    with open(IN_CSV) as f:
        pool = list(csv.DictReader(f))
    dr1_ids = sorted(r["dr1_source_id"] for r in pool)
    print("pool stars:", len(pool))

    # hop 0: DR1 -> DR2 (labels came from gaiadr2.vari_rrlyrae keyed by DR2 id).
    # Reverse lookup returns every DR2 source that lists this DR1 as a
    # neighbour; keep all rows, pick the closest match at merge time.
    def q2(inlist):
        return ("SELECT dr1_source_id AS key, dr2_source_id, angular_distance "
                "FROM gaiadr2.dr1_neighbourhood "
                "WHERE dr1_source_id IN (" + inlist + ")")
    h2 = hop(os.path.join(XM_DIR, "dr1_to_dr2.csv"), dr1_ids, q2)
    dr2_of = {}
    for r in h2:
        try:
            d = float(r["angular_distance"])
        except ValueError:
            d = 9e9
        lst = dr2_of.setdefault(r["key"], [])
        lst.append((d, r["dr2_source_id"]))
    dr2_ids = sorted({v for s in dr2_of.values() for _, v in s})
    print("dr2 ids:", len(dr2_ids))

    # hop 1: DR2 -> DR3 (dr2_neighbourhood has no rank column: keep all,
    # closest wins at merge)
    def q3(inlist):
        return ("SELECT n.dr2_source_id AS key, n.dr3_source_id, "
                "n.angular_distance, r.pf, r.p1_o, r.pf_error, r.p1_o_error "
                "FROM gaiadr3.dr2_neighbourhood AS n "
                "JOIN gaiadr3.vari_rrlyrae AS r ON n.dr3_source_id = r.source_id "
                "WHERE n.dr2_source_id IN (" + inlist + ")")
    h3 = hop(os.path.join(XM_DIR, "dr2_to_dr3.csv"), dr2_ids, q3)

    # hop 2: DR3 -> DR4 (no rank column; keep nearest angular_distance client-side)
    dr3_ids = sorted({r["dr3_source_id"] for r in h3 if r["dr3_source_id"]})
    print("matched into DR3:", len(dr3_ids))

    def q4(inlist):
        return ("SELECT n.dr3_source_id AS key, n.source_id AS dr4_source_id, "
                "n.angular_distance, r.pf, r.p1_o, r.pf_error, r.p1_o_error "
                "FROM gaiadr4.dr3_neighbourhood AS n "
                "JOIN gaiadr4.vari_rrlyrae AS r ON n.source_id = r.source_id "
                "WHERE n.dr3_source_id IN (" + inlist + ")")
    h4 = hop(os.path.join(XM_DIR, "dr3_to_dr4.csv"), dr3_ids, q4)
    best = {}
    for r in h4:
        try:
            d = float(r["angular_distance"])
        except ValueError:
            d = 9e9
        if r["key"] not in best or d < float(best[r["key"]]["angular_distance"]):
            best[r["key"]] = r
    print("matched into DR4:", len(best))

    # join back to the pool: closest match at each hop, counts recorded
    d3 = {}
    for r in h3:
        d3.setdefault(r["key"], []).append(r)
    for lst in d3.values():
        lst.sort(key=lambda r: float(r["angular_distance"] or 9e9))
    with open(OUT_CSV, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dr1_source_id", "dr2_source_id", "dr2_pf", "dr2_p1_o",
                    "n_dr2_matches", "n_dr3_matches", "dr3_source_id",
                    "dr3_pf", "dr3_p1_o",
                    "dr3_pf_error", "dr3_p1_o_error", "dr3_angdist_arcsec",
                    "dr4_source_id", "dr4_pf", "dr4_p1_o",
                    "dr4_pf_error", "dr4_p1_o_error", "dr4_angdist_arcsec"])
        for r in pool:
            cands = sorted(dr2_of.get(r["dr1_source_id"], []))
            dr2id = cands[0][1] if cands else ""
            hits = d3.get(dr2id, [])
            hit = hits[0] if hits else None
            src3 = hit["dr3_source_id"] if hit else ""
            hit4 = best.get(src3)
            w.writerow([r["dr1_source_id"], dr2id,
                        r["pf"], r["p1_o"], len(cands), len(hits), src3,
                        hit["pf"] if hit else "", hit["p1_o"] if hit else "",
                        hit["pf_error"] if hit else "",
                        hit["p1_o_error"] if hit else "",
                        hit["angular_distance"] if hit else "",
                        hit4["dr4_source_id"] if hit4 else "",
                        hit4["pf"] if hit4 else "",
                        hit4["p1_o"] if hit4 else "",
                        hit4["pf_error"] if hit4 else "",
                        hit4["p1_o_error"] if hit4 else "",
                        hit4["angular_distance"] if hit4 else ""])
    print("wrote", OUT_CSV)


if __name__ == "__main__":
    main()
