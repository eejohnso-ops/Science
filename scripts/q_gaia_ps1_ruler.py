#!/usr/bin/env python3
"""Q21: full-ruler harvest for MAST gaia-ps1 candidate (2026-12-23).

Post-GO design (FINDINGS 2026-12-23): graded population = Gaia LPV-flag
sources with COMPLETE 5-band PS1 mean-stack stats (completeness is part
of the feature contract, decided by the loader, so eligibility cannot
leak a goal-terminal value). Sample: TOP 80k LPV x best_neighbour pairs
-> feature fetch in 150-id chunks -> keep complete rows until 40k
positives; negatives from vari_summary in_vari_long_period_variable=0
same route, until 40k complete. Output data/gaia_ps1/ruler80k.tsv
(local-only; MANIFEST: md5, counts, exact queries). Zero scored asks;
zero referee families. Resumable-ish: reruns rebuild (queries are
ORDER BY source_id, deterministic prefix, so a rerun reuses work).
"""
import hashlib
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import q_mast_pilot as Q

OUT = ROOT / "data" / "gaia_ps1"
NPOS = NNEG = 40000
NANISH_SET = {"", "-999", "-999.0", "NULL", "null", "NaN"}
# meanobjectview rastack/decstack are -999 placeholders (positions live on
# the Gaia side) - a completeness filter over them would keep zero rows.
RULER_FEATS = [c for c in Q.FEATCOLS if c not in ("rastack", "decstack")]
FETCH_CAP_POS = 150000   # stop pairing early if delivery is this dense
FETCH_CAP_NEG = 250000


def fetch_pairs(label, cap):
    where = ("v.source_id IS NOT NULL" if label == "lpv"
             else "s.in_vari_long_period_variable = 0")
    tbl = ("dbo.vari_long_period_variable v" if label == "lpv"
           else "dbo.vari_summary s")
    join = ("JOIN dbo.panstarrs1_best_neighbour b ON b.source_id = v.source_id"
            if label == "lpv" else
            "JOIN dbo.panstarrs1_best_neighbour b ON b.source_id = s.source_id")
    pairs, last = [], 0
    while len(pairs) < cap:
        # BUG FIX 2026-12-23: page size must bound on COUNT fetched, not on
        # the last source_id (cap - source_id went hugely negative ->
        # "TOP -5.6e17" 400).
        top = min(10000, cap - len(pairs))
        q = (f"SELECT TOP {top} b.source_id, b.original_ext_source_id "
             f"FROM {tbl} {join} WHERE {where} "
             f"AND b.original_ext_source_id IS NOT NULL "
             f"AND b.source_id > {last} ORDER BY b.source_id")
        _, rows = Q.parse_vot(Q.query(Q.GAIA, q))
        if not rows:
            break
        for r in rows:
            pairs.append((r[0], int(r[1])))
            last = int(r[0])
        print(f"  pairs {label}: {len(pairs)} (last sid {last})", flush=True)
    return pairs


CACHE = OUT / ".featcache.tsv"


def load_cache():
    feats = {}
    if CACHE.exists():
        for l in CACHE.read_text().splitlines():
            p = l.split("\t")
            if len(p) == 1 + len(RULER_FEATS):
                feats[int(p[0])] = p[1:]
    return feats


def fetch_features(oids, feats):
    # resume cache (2026-12-23): a mid-run death no longer costs the whole
    # ~2 h fetch; every chunk is appended as soon as it lands.
    todo = [o for o in sorted(set(oids)) if o not in feats]
    with CACHE.open("a") as cf:
        for c in range(0, len(todo), 150):
            chunk = ",".join(str(o) for o in todo[c:c + 150])
            q = (f"SELECT objid, {', '.join(RULER_FEATS)} "
                 f"FROM dbo.meanobjectview WHERE objid IN ({chunk})")
            _, rows = Q.parse_vot(Q.query(Q.PS1, q))
            for r in rows:
                feats[int(r[0])] = r[1:]
                cf.write("\t".join([r[0]] + r[1:]) + "\n")
            cf.flush()
            if c % 3000 == 0 or c + 150 >= len(todo):
                print(f"  features {min(c+150, len(todo))}/{len(todo)} "
                      f"(cache {len(feats)})", flush=True)
            time.sleep(1.5)
    return feats


def complete(vals):
    return all(v not in NANISH_SET for v in vals)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    header = ["source_id", "label", "psstak_oid"] + RULER_FEATS
    rows, stats = [], {}
    feats = load_cache()
    print(f"feature cache: {len(feats)} objects", flush=True)
    for label, want, cap in (("lpv", NPOS, FETCH_CAP_POS),
                             ("nonlpv", NNEG, FETCH_CAP_NEG)):
        pairs = fetch_pairs("lpv" if label == "lpv" else "nonlpv", cap)
        got, tried = 0, 0
        i = 0
        while got < want and i < len(pairs):
            batch = pairs[i:i + 3000]
            i += 3000
            fetch_features([o for _, o in batch], feats)
            for sid, oid in batch:
                v = feats.get(oid)
                tried += 1
                if v is None or not complete(v):
                    continue
                rows.append([sid, "1" if label == "lpv" else "0",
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
    sl = OUT / "ruler80k.tsv"
    sl.write_text("\n".join(["\t".join(header)] +
                            ["\t".join(r) for r in rows]) + "\n")
    md5 = hashlib.md5(sl.read_bytes()).hexdigest()
    (OUT / "MANIFEST").write_text(
        f"ruler80k.tsv rows={len(rows)} pos={npos} neg={len(rows)-npos} md5={md5}\n"
        f"stats {stats}\n"
        f"built {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} via "
        f"MAST vo-tap; pair query per label TOP-page source_id>last; "
        f"features meanobjectview objid IN-chunks of 150\n"
        f"NOTE: complete-stats filter applied in-slice (no NaN feature);\n"
        f"see q_gaia_ps1_ruler.py for exact queries.\n")
    print(f"wrote {sl}: {len(rows)} rows md5 {md5}")


if __name__ == "__main__":
    main()
