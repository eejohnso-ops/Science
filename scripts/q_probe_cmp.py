#!/usr/bin/env python3
"""Q5 feasibility probe: is the CMP engine usable as a persist arm?

The CMP 170HX currently hosts qwen-swap (ollama shim on :11436 ->
on-demand strata :11435, gated so it never touches the 3090). persist.py
speaks the loop-kit serve API (/metrics, /v1/models, chat/completions).
This probe is READ-ONLY: port presence + OpenAI-surface discovery, no
service starts, no model loads. A usable arm needs a persistent /v1
listener; we only find out whether one exists today.
Exit 0 = probe completed; nonzero = probe itself failed.
"""
import json
import socket
import urllib.request

PORTS = [11434, 11435, 11436, 11437, 8106, 8107]
PATHS = ["/v1/models", "/api/tags", "/metrics"]


def http(url):
    req = urllib.request.Request(url, headers={"User-Agent": "loop-kit arm probe"})
    try:
        with urllib.request.urlopen(req, timeout=8) as r:
            body = r.read(600).decode("utf-8", "replace")
        return f"HTTP {r.status}: {body[:200]}"
    except Exception as e:
        return f"FAILED {str(e)[:120]}"


if __name__ == "__main__":
    for p in PORTS:
        with socket.socket() as s:
            s.settimeout(3)
            openp = s.connect_ex(("127.0.0.1", p)) == 0
        print(f"127.0.0.1:{p}: {'open' if openp else 'closed'}")
        if not openp:
            continue
        for path in PATHS:
            print(f"   GET {path} -> {http(f'http://127.0.0.1:{p}{path}')}")
    try:
        d = json.loads(urllib.request.urlopen(
            "http://127.0.0.1:11436/api/tags", timeout=8).read())
        print("ollama-shim models:", [m.get("name") for m in d.get("models", [])])
    except Exception as e:
        print("ollama-shim tags:", "unreachable", str(e)[:100])
