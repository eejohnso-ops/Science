#!/usr/bin/env python3
"""Q33: full-ruler harvest for the RRLYR x PS1 candidate (rung 3) (2026-12-23).

Next-ruler rung after gaia-ps1 CLOSED (Q29 census, results/xsurvey/
vari_probe.md): label = dbo.vari_summary.in_vari_rrlyrae = 1
(Gaia RRLyrae-class eclipsing-binary variability, 1.23M join-eligible) vs
in_vari_rrlyrae = 0. Same decoded
route as q_gaia_ps1_ruler.py (clone-diff): TOP-page source_id pairs x
panstarrs1_best_neighbour, features from meanobjectview objid
IN-chunks of 150, complete-32-feature eligibility decided by loader.
EB RRLyr large-amplitude periodic signal - saturation suspect, the ladder rules judge it anyway is real astrophysics (not a catalog-
missingness shortcut); amplitude is large but shape-less in stacks, ladder decides
is plausible - the ladder decides, nothing else.
Output data/gaia_ps1/ruler80k_rrl.tsv (local-only; MANIFEST appended
with md5 + counts). Feature cache SHARED (.featcache.tsv).
Zero scored asks; no referee families.
"""
import hashlib
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import q_mast_pilot as Q
import q_gaia_ps1_ruler as R

OUT = ROOT / "data" / "gaia_ps1"
NPOS = NNEG = 40000
FETCH_CAP_POS = 300000
FETCH_CAP_NEG = 300000


def fetch_pairs(label, cap):
    where = ("s.in_vari_rrlyrae = 1" if label == "rrl" else "s.in_vari_rrlyrae = 0")
    pairs, last = [], 0
    while len(pairs) < cap:
        top = min(10000, cap - len(pairs))
        q = (f"SELECT TOP {top} b.source_id, b.original_ext_source_id "
             f"FROM dbo.vari_summary s "
             f"JOIN dbo.panstarrs1_best_neighbour b ON b.source_id = s.source_id "
             f"WHERE {where} AND b.original_ext_source_id IS NOT NULL "
             f"AND b.source_id > {last} ORDER BY b.source_id")
        _, rows = Q.parse_vot(Q.query(Q.GAIA, q))
        if not rows:
            break
        for r in rows:
            pairs.append((r[0], int(r[1])))
            last = int(r[0])
        print(f"  pairs {label}: {len(pairs)} (last sid {last})", flush=True)
    return pairs


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    header = ["source_id", "label", "psstak_oid"] + R.RULER_FEATS
    rows, stats = [], {}
    feats = R.load_cache()
    print(f"feature cache: {len(feats)} objects", flush=True)
    for label, want, cap in (("rrl", NPOS, FETCH_CAP_POS),
                             ("nonrrl", NNEG, FETCH_CAP_NEG)):
        pairs = fetch_pairs(label, cap)
        got, tried = 0, 0
        i = 0
        while got < want and i < len(pairs):
            batch = pairs[i:i + 3000]
            i += 3000
            feats = R.fetch_features([o for _, o in batch], feats)
            for sid, oid in batch:
                v = feats.get(oid)
                tried += 1
                if v is None or not R.complete(v):
                    continue
                rows.append([sid, "1" if label == "rrl" else "0",
                             str(oid)] + v)
                got += 1
                if got >= want:
                    break
        stats[label] = (tried, got)
        print(f"label {label}: kept {got} complete of {tried} fetched",
              flush=True)
    npos = sum(1 for r in rows if r[1] == "1")
    if npos < 5000 or len(rows) - npos < 5000:
        raise SystemExit(f"slice too thin to be a ruler: {npos} pos / "
                         f"{len(rows) - npos} neg - inspect delivery stats")
    sl = OUT / "ruler80k_rrl.tsv"
    sl.write_text("\n".join(["\t".join(header)] +
                            ["\t".join(r) for r in rows]) + "\n")
    md5 = hashlib.md5(sl.read_bytes()).hexdigest()
    with (OUT / "MANIFEST").open("a") as mf:
        mf.write(
            f"ruler80k_rrl.tsv rows={len(rows)} pos={npos} "
            f"neg={len(rows)-npos} md5={md5}\n"
            f"agn stats {stats}\n"
            f"built {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} "
            f"via MAST vo-tap; label in_vari_rrlyrae (Q29 census); pair query "
            f"TOP-page source_id>last; features meanobjectview objid "
            f"IN-chunks of 150; complete-stats filter in-slice; see "
            f"q_rrl_ps1_ruler.py for exact queries.\n")
    print(f"wrote {sl}: {len(rows)} rows md5 {md5}")


if __name__ == "__main__":
    main()
