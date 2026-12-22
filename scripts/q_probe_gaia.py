#!/usr/bin/env python3
"""Q3 feasibility probe: Gaia variability with REAL labels via ESAC TAP.

Candidate ruler for the next program arc: rank sources for a real label
family (e.g. Blazhko RR Lyrae, long-period variables) where labels come
from published classifications, NOT planted signals. ESAC TAP was
reachable as of Night-14/15; CDS/VizieR was 404. This probe only answers:
which TAP tables exist, are they populated, and how big is a realistic
labeled slice. No ruler is built here; the ladder decision comes after.

Exit 0 = probe completed (even if the verdict is negative); exit != 0 =
probe itself failed.
"""
import json
import urllib.parse
import urllib.request

TAP = "https://gea.esac.esa.int/tap-server/tap"


def get(url, timeout=60):
    req = urllib.request.Request(url, headers={"User-Agent": "loop-kit ruler probe"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read().decode("utf-8", "replace")


def sync(query):
    q = urllib.parse.urlencode({"QUERY": query, "FORMAT": "json"})
    return json.loads(get(f"{TAP}/sync?{q}", timeout=120))


def main():
    print("TAP reachability:", get(TAP, 30)[:120].replace("\n", " ")[:120])
    for pat in ("vari%class%", "blazhko%", "rr_lyrae%", "variable%"):
        try:
            s = sync("SELECT TOP 20 schema_name, table_name FROM information_schema.tables "
                     f"WHERE LOWER(table_name) LIKE '%{pat}%'")
            print(f"tables like {pat!r}:", [(r.get("schema_name"), r.get("table_name")) for r in s])
        except Exception as e:
            print(f"tables like {pat!r}: FAILED {e}")
    # labelled-variability candidates, if present: sizes
    for tbl in ("gaiadr3.vari_class_extended", "gaiadr3.vari_summary", "external.gaiaedr3_lrgv"):
        try:
            n = sync(f"SELECT COUNT(*) AS n FROM {tbl}")
            print(tbl, "rows:", n[0].get("n") if n else None)
        except Exception as e:
            print(tbl, ": unavailable (", str(e)[:100], ")")


if __name__ == "__main__":
    main()
