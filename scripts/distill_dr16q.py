#!/usr/bin/env python3
"""Distill DR16Q_Superset_v3.fits -> data/dr16q/sdssq_series.csv.

Pure stdlib: a minimal FITS binary-table reader (no numpy on this box;
the program eats its own stdlib dogfood).

Task family (new ruler, 2026-12-20): photometric QSO-vs-star
classification on the DR16Q *superset* - both classes passed through
the same eBOSS QSO-targeting pipeline, so selection is shared.
Label: IS_QSO_FINAL in {1,2} -> QSO (y=1); AUTOCLASS_PQN == 'STAR'
with IS_QSO_FINAL == 0 -> star (y=0). Galaxies / BALs / odd flags are
EXCLUDED from the working set entirely.

Features (the ONLY thing the verifier passes to artifacts): ugriz
magnitudes + errors, WISE W1/W2 + errors. Spectroscopic redshift is
carried in the series for QA/stratification but NEVER crosses the
rank() contract boundary (verifier drops it; seed contract says so).

usage:
  python3 scripts/distill_dr16q.py --inspect   # header + column map
  python3 scripts/distill_dr16q.py             # distill (seeded sample)
"""
import argparse
import hashlib
import random
import struct

FITS_BLOCK = 2880
SRC = "data/dr16q/DR16Q_Superset_v3.fits"
OUT = "data/dr16q/sdssq_series.csv"

# FITS TFORM char -> (struct char, byte size)
_TF = {"I": ("H", 2), "J": ("i", 4), "K": ("q", 8), "D": ("d", 8),
       "E": ("f", 4), "L": ("?", 1), "B": ("B", 1), "X": ("B", 1)}


def _cards(block):
    out = {}
    for i in range(0, FITS_BLOCK, 80):
        card = block[i:i + 80]
        key = card[:8].decode("latin-1").strip()
        if key == "END" and card[8:].strip() == b"":
            out["_END"] = True
            continue
        if len(card) < 11 or card[8:9] != b"=" or key in ("COMMENT",
                                                          "HISTORY"):
            continue
        val = card[10:].decode("latin-1").strip()
        if val.startswith("'"):
            val = val.split("'")[1] if val.count("'") >= 2 else ""
        else:
            val = val.split("/")[0].strip()
            try:
                val = int(val)
            except ValueError:
                try:
                    val = float(val)
                except ValueError:
                    pass
        out[key] = val
    return out


def find_bintable(f):
    """Advance f to the start of the BINTABLE data; return header fields."""
    while True:
        fields, header_bytes = {}, 0
        while True:
            block = f.read(FITS_BLOCK)
            if len(block) < FITS_BLOCK:
                raise SystemExit("EOF: no BINTABLE HDU")
            header_bytes += FITS_BLOCK
            fields.update(_cards(block))
            if fields.get("_END"):
                break
        if fields.get("XTENSION") == "BINTABLE":
            return fields
        # some other HDU: skip its data
        n1, n2 = fields.get("NAXIS1", 0), fields.get("NAXIS2", 0)
        if n1 and n2:
            ln = 1
            for ax in ("NAXIS1", "NAXIS2", "NAXIS3"):
                v = fields.get(ax, 0)
                if v:
                    ln *= v
            f.seek(f.tell() + ln + (-ln % FITS_BLOCK))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inspect", action="store_true")
    ap.add_argument("--nqso", type=int, default=12000)
    ap.add_argument("--nstar", type=int, default=12000)
    ap.add_argument("--seed", type=int, default=20261220)
    a = ap.parse_args()

    with open(SRC, "rb") as f:
        fields = find_bintable(f)
        nfields = fields["TFIELDS"]
        rowbytes = fields["NAXIS1"]
        nrows = fields["NAXIS2"]
        forms, names = [], []
        for i in range(1, nfields + 1):
            forms.append(str(fields["TFORM%d" % i]))
            names.append(str(fields.get("TTYPE%d" % i, "C%d" % i)).strip())
        cols, off = [], 0
        fmt = ">"
        for name, form in zip(names, forms):
            s, j = form, 0
            while j < len(s) and s[j].isdigit():
                j += 1
            rep = int(s[:j]) if j else 1
            tc = s[j]
            if tc == "A":
                cols.append((name, None, off, rep))
                fmt += "%ds" % rep
                off += rep
            elif tc in _TF:
                sc, sz = _TF[tc]
                for k in range(rep):
                    cols.append((name if rep == 1 else name + str(k),
                                 sc, off, sz))
                    fmt += sc
                    off += sz
            else:
                raise SystemExit("unhandled TFORM %r for %s" % (form, name))
        assert off == rowbytes, (off, rowbytes)
        if a.inspect:
            print("rows:", nrows, "bytes/row:", rowbytes)
            for name, sc, o, sz in cols:
                print(f"  {name:22s} off={o:5d} size={sz:4d} struct={sc}")
            return
        rd = struct.Struct(fmt)
        colnames = [c[0] for c in cols]

        want = ["RA", "DEC", "PLATE", "MJD", "FIBERID", "IS_QSO_FINAL",
                "Z", "AUTOCLASS_PQN", "PRIM_REC",
                "UMAG", "GMAG", "RMAG", "IMAG", "ZMAG",
                "UMAG_ERR", "GMAG_ERR", "RMAG_ERR", "IMAG_ERR", "ZMAG_ERR",
                "W1MAG", "W2MAG", "W1MAG_ERR", "W2MAG_ERR"]
        missing = [w for w in want if w not in colnames]
        if missing:
            print("columns present:", colnames)
            raise SystemExit("missing: %s" % missing)

        rng = random.Random(a.seed)
        idx = set(rng.sample(range(nrows), 40 * (a.nqso + a.nstar)))

        def ok(v):
            for m in ("RMAG", "GMAG", "IMAG", "ZMAG"):
                x = v[m]
                if x is None or not (17.0 < x < 21.0):
                    return False
            if v["RMAG_ERR"] is None or v["RMAG_ERR"] > 0.2:
                return False
            if v["UMAG"] is None or v["UMAG_ERR"] is None or v["UMAG_ERR"] > 0.5:
                return False
            return True

        rows_q, rows_s = [], []
        need_q, need_s = 3 * a.nqso, 3 * a.nstar
        for i in range(nrows):
            buf = f.read(rowbytes)
            if len(buf) < rowbytes:
                break
            if i not in idx:
                continue
            vals = dict(zip(colnames, rd.unpack(buf)))
            prim = vals.get("PRIM_REC", 1)
            if prim == 0:
                continue
            cls = (vals["AUTOCLASS_PQN"] or b"").decode("latin-1").strip() \
                if isinstance(vals["AUTOCLASS_PQN"], bytes) \
                else str(vals["AUTOCLASS_PQN"] or "").strip()
            qso = vals["IS_QSO_FINAL"] in (1, 2)
            if qso and len(rows_q) < need_q and ok(vals):
                rows_q.append(vals)
            elif (not qso) and cls == "STAR" and len(rows_s) < need_s \
                    and ok(vals):
                rows_s.append(vals)
            if len(rows_q) >= need_q and len(rows_s) >= need_s:
                break

        q, s = rows_q[: a.nqso], rows_s[: a.nstar]
        print(f"collected (3x oversample): qso={len(rows_q)} star={len(rows_s)}"
              f" -> writing {len(q)} + {len(s)}")
        sel = q + s
        rng.shuffle(sel)
        with open(OUT, "w") as fo:
            fo.write("id,ra,dec,u,g,r,i,z,ue,ge,re,ie,ze,w1,w2,w1e,w2e,zrep,y\n")
            for n, v in enumerate(sel, 1):
                def fv(k):
                    x = v[k]
                    return "" if x is None else "%.4f" % x
                fo.write("%d,%.7f,%.7f,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,"
                         "%s,%s,%s,%d\n" % (
                             n, v["RA"], v["DEC"],
                             fv("UMAG"), fv("GMAG"), fv("RMAG"), fv("IMAG"),
                             fv("ZMAG"), fv("UMAG_ERR"), fv("GMAG_ERR"),
                             fv("RMAG_ERR"), fv("IMAG_ERR"), fv("ZMAG_ERR"),
                             fv("W1MAG"), fv("W2MAG"), fv("W1MAG_ERR"),
                             fv("W2MAG_ERR"), "%.4f" % (v["Z"] or 0.0),
                             1 if v["IS_QSO_FINAL"] in (1, 2) else 0))
        print("wrote", OUT)
        with open(OUT, "rb") as fh:
            print("md5:", hashlib.md5(fh.read()).hexdigest())


if __name__ == "__main__":
    main()
