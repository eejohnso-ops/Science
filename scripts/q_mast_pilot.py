#!/usr/bin/env python3
"""Q18: MAST GaiaLPV x PS1-stack PILOT (2026-12-23).

Cross-survey ruler candidate (label: Gaia in_vari_long_period_variable;
features: PS1 DR2 mean-stack per-object light statistics - mean, stdev,
min, max, npt per filter: different instrument AND pipeline, the pattern
both closed rulers demand). Everything server-side at MAST except the
one-hop oid lookup:
  gaiadr3 service: dbo.vari_long_period_variable / dbo.vari_summary JOIN
    dbo.panstarrs1_join (source_id -> PS1 ipp oid) - 10k positives +
    10k negatives, ORDER BY source_id (deterministic).
  ps1dr2 service: dbo.meanobjectview WHERE ippobjid IN (chunks of 400).
Pilot only: 20k sources; if the ladder band lands right (0.70-0.92,
saturation >=0.99 = dead), scale to a full ruler slice. Local-only
(output dir gitignored under data/), MANIFEST with md5s + exact queries.
Zero scored asks; zero referee families.
"""
import hashlib
import pathlib
import time
import urllib.parse
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "gaia_ps1"
GAIA = "https://mast.stsci.edu/vo-tap/api/v0.1/gaiadr3/sync"
PS1 = "https://mast.stsci.edu/vo-tap/api/v0.1/ps1dr2/sync"

FEATCOLS = ("gmeanpsfmag gmeanpsfmagerr gmeanpsfmagstd gmeanpsfmagmin "
            "gmeanpsfmagmax gmeanpsfmagnpt rmeanpsfmag rmeanpsfmagerr "
            "rmeanpsfmagstd rmeanpsfmagmin rmeanpsfmagmax rmeanpsfmagnpt "
            "imeanpsfmag imeanpsfmagerr imeanpsfmagstd imeanpsfmagmin "
            "imeanpsfmagmax imeanpsfmagnpt zmeanpsfmag zmeanpsfmagerr "
            "zmeanpsfmagstd zmeanpsfmagmin zmeanpsfmagmax zmeanpsfmagnpt "
            "ymeanpsfmag ymeanpsfmagerr ymeanpsfmagstd ymeanpsfmagmin "
            "ymeanpsfmagmax ymeanpsfmagnpt nstackdetections ndetections "
            "rastack decstack").split()


def query(url, adql, tries=3):
    # NOTE (2026-12-23): the ps1dr2 sync endpoint 400s if PHASE or MAXREC are
    # posted; the gaiadr3 endpoint tolerates them. Send the minimum trio.
    data = urllib.parse.urlencode({"REQUEST": "doQuery", "LANG": "ADQL",
                                   "QUERY": adql}).encode()
    for k in range(tries):
        try:
            body = urllib.request.urlopen(
                urllib.request.Request(url, data=data,
                                       headers={"User-Agent": "loop-kit ruler probe"}),
                timeout=300).read().decode("utf-8", "replace")
            if 'QUERY_STATUS" value="ERROR' in body:
                msg = body.split("<uws:message>" if "<uws:message>" in body
                                 else 'value="ERROR')[1:2]
                raise RuntimeError("service error: " + (msg[0][:300] if msg else body[:300]))
            return body
        except Exception as e:
            print("  retry", k, str(e)[:200], flush=True)
            time.sleep(20 * (k + 1))
    raise SystemExit("query failed: " + adql[:160])


def parse_vot(body):
    import re
    fields = re.findall(r'<FIELD name="([^"]+)"', body)
    rows = []
    for tr in re.findall(r"<TR[^>]*>(.*?)</TR>", body, re.S):
        tds = re.findall(r"<TD[^>]*>(.*?)</TD>", tr, re.S)
        if len(tds) == len(fields):
            rows.append([t.strip() for t in tds])
    return fields, rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    # 1) pairs. VERIFIED 2026-12-23: panstarrs1_best_neighbour.original_ext_
    # source_id IS the MAST ps1dr2 64-bit objid (direct lookup hit with
    # positions on the Gaia side). (panstarrs1_join is a Gaia-side table with
    # a tile-scoped oid - wrong table; xm_flag is a bitstring - never filter
    # it with "= 0".)
    q_pos = ("SELECT TOP 10000 b.source_id, b.original_ext_source_id "
             "FROM dbo.vari_long_period_variable v "
             "JOIN dbo.panstarrs1_best_neighbour b ON b.source_id = v.source_id "
             "WHERE b.original_ext_source_id IS NOT NULL "
             "ORDER BY b.source_id")
    _, pos = parse_vot(query(GAIA, q_pos))
    print("positives joined:", len(pos), flush=True)
    q_neg = ("SELECT TOP 10000 b.source_id, b.original_ext_source_id "
             "FROM dbo.vari_summary s "
             "JOIN dbo.panstarrs1_best_neighbour b ON b.source_id = s.source_id "
             "WHERE s.in_vari_long_period_variable = 0 "
             "AND b.original_ext_source_id IS NOT NULL "
             "ORDER BY b.source_id")
    _, neg = parse_vot(query(GAIA, q_neg))
    print("negatives joined:", len(neg), flush=True)
    if len(pos) < 100 or len(neg) < 100:
        raise SystemExit("join delivery too thin - NO-GO pilot")

    # 2) features (chunked IN lists)
    oids = sorted({int(o) for _, o in pos + neg})
    feats = {}
    # MAST ps1dr2 400s when the ADQL string exceeds ~5-8k chars: keep chunks
    # at 150 objids (verified 2026-12-23: 200 ok, 400 fails).
    for c in range(0, len(oids), 150):
        chunk = ",".join(str(o) for o in oids[c:c + 150])
        q = (f"SELECT objid, {', '.join(FEATCOLS)} FROM dbo.meanobjectview "
             f"WHERE objid IN ({chunk})")
        _, rows = parse_vot(query(PS1, q))
        for r in rows:
            feats[int(r[0])] = r[1:]
        print(f"  features {min(c+150, len(oids))}/{len(oids)} "
              f"({len(feats)} objects)", flush=True)
        time.sleep(2)

    # 3) write slice: source_id, label, oid, features
    labeled = [(s, o, 1) for s, o in pos] + [(s, o, 0) for s, o in neg]
    lines = ["source_id\tlabel\tpsstak_oid\t" + "\t".join(FEATCOLS)]
    nlab = 0
    for sid, oid, lab in labeled:
        f = feats.get(int(oid))
        if f is None:
            continue
        lines.append("\t".join([sid, str(lab), str(oid)] + f))
        nlab += lab
    sl = OUT / "pilot40k.tsv"
    sl.write_text("\n".join(lines) + "\n")
    md5 = hashlib.md5(sl.read_bytes()).hexdigest()
    (OUT / "MANIFEST").write_text(
        f"pilot40k.tsv rows={len(lines)-1} pos={nlab} md5={md5}\n"
        f"built {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} via MAST vo-tap\n"
        f"labels+joins: {GAIA}\n  {q_pos}\n  {q_neg}\n"
        f"features: {PS1} dbo.meanobjectview IN-chunks\n")
    print(f"wrote {sl}: {len(lines)-1} rows, {nlab} positives, md5 {md5}")


if __name__ == "__main__":
    main()
