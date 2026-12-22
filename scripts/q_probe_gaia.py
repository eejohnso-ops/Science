#!/usr/bin/env python3
"""Q3 feasibility probe: Gaia variability with REAL labels via ESAC TAP. (v2)

v1 lesson (recorded 2026-12-22): GET-with-query-string sync is flaky here and
`information_schema` is not ADQL. Working form: POST to /sync with
REQUEST=doQuery, LANG=ADQL, FORMAT=json; discovery via TAP_SCHEMA.tables;
503s are transient load - retry. JSON payload = {"metadata": [...], "data":
[[row cells]]}. v2 answered what v1 could not: the DR3 variability family
exists (vari_summary = 11.75M classified sources; per-class tables
vari_rrlyrae, vari_cepheid, vari_long_period_variable, ...); no external
blazhko table, but the RR Lyrae family carries Blazhko flags worth checking.

Exit 0 = probe completed (even if the verdict is negative); exit != 0 = probe
itself failed.
"""
import json
import time
import urllib.error
import urllib.parse
import urllib.request

TAP = "https://gea.esac.esa.int/tap-server/tap"


def sync(query, tries=3):
    data = urllib.parse.urlencode(
        {"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "json", "QUERY": query}).encode()
    req = urllib.request.Request(TAP + "/sync", data=data,
                                 headers={"User-Agent": "loop-kit ruler probe"})
    for a in range(tries):
        try:
            return json.loads(urllib.request.urlopen(req, timeout=150).read().decode())["data"]
        except urllib.error.HTTPError as e:
            if e.code == 503 and a < tries - 1:
                time.sleep(15)
                continue
            return f"ERR {e.code}"


def main():
    print("gaiadr3 vari tables:",
          sync("SELECT table_name FROM TAP_SCHEMA.tables WHERE schema_name='gaiadr3' "
               "AND LOWER(table_name) LIKE '%vari%'"))
    time.sleep(2)
    print("external vari tables:",
          sync("SELECT table_name FROM TAP_SCHEMA.tables WHERE LOWER(schema_name)='external' "
               "AND LOWER(table_name) LIKE '%vari%'"))
    time.sleep(2)
    for t in ("gaiadr3.vari_summary", "gaiadr3.vari_rrlyrae",
              "gaiadr3.vari_long_period_variable"):
        print(t, "rows:", sync(f"SELECT COUNT(*) AS n FROM {t}"))
        time.sleep(2)


if __name__ == "__main__":
    main()
