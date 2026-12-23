#!/usr/bin/env python3
"""Q29: Gaia variability-label census for the NEXT ruler (2026-12-23).

gaia-ps1 arc closed; next rung is a fresh ruler on the same decoded
MAST machinery (gaia label tables x panstarrs1_best_neighbour x
meanobjectview features). Probe ONLY: vari_summary column inventory +
per-class counts + a join-cardinality check for the candidate labels.
Zero scored asks, no families. Candidate rules (pre-committed here):
a label needs joined-eligible prevalence >= 20k (ruler-scale like
ruler80k) AND expected difficulty spread (not another LPV-style
saturated amplitude ruler - the ladder itself judges that next).
"""
import sys
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import q_mast_pilot as Q

OUT = ROOT / "results" / "xsurvey"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    lines = []
    # 1) column inventory
    cols, _ = Q.parse_vot(Q.query(
        Q.GAIA, "SELECT TOP 1 * FROM dbo.vari_summary"))
    lines.append("vari_summary columns: " + ", ".join(cols))
    vari_cols = [c for c in cols if c.lower().startswith("in_vari")]
    lines.append("in_vari_* flags: " + ", ".join(vari_cols))
    # 2) counts - one COUNT per flag (SUM in a single query 500'd: at least
    # one flag column is not numerically summable, likely
    # in_vari_classification_result)
    numeric = [c for c in vari_cols if c != "in_vari_classification_result"]
    lines.append("counts:")
    n = Q.parse_vot(Q.query(Q.GAIA, "SELECT COUNT(*) FROM dbo.vari_summary"))[1][0][0]
    lines.append(f"  TOTAL vari_summary rows = {n}")
    for c in numeric:
        _, rows = Q.parse_vot(Q.query(
            Q.GAIA, f"SELECT COUNT(*) FROM dbo.vari_summary WHERE {c} = 1"))
        lines.append(f"  {c} = 1: {rows[0][0] if rows else '?'}")
    # 3) join cardinality for the two leading candidates (EB + SP):
    # pairs with best_neighbour where the label flag is 1
    for cand in numeric:
        if "long_period" in cand:
            continue  # the closed ruler
        q = (f"SELECT COUNT(*) FROM dbo.vari_summary s "
             f"JOIN dbo.panstarrs1_best_neighbour b ON b.source_id = s.source_id "
             f"WHERE s.{cand} = 1 AND b.original_ext_source_id IS NOT NULL")
        _, rows = Q.parse_vot(Q.query(Q.GAIA, q))
        lines.append(f"join cardinality {cand} = 1: {rows[0][0] if rows else '?'}")
    txt = "\n".join(lines) + "\n"
    (OUT / "vari_probe.md").write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()
