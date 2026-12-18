#!/usr/bin/env python3
"""Harness-side sandbox runner for the pulsar-rank verifier (NOT the artifact).

verify.py pickles {allowed, path, train, test} to stdin. This runs rank.py in
an in-memory namespace with restricted builtins and RLIMITs, and answers
{"order": [...]} or {"error": "..."} on stdout.

Layer 2 of STARTER rule 6: builtins minus open/eval/exec/compile (and friends),
__import__ replaced by a guarded importer against the same default-deny
allow-list verify.py's AST layer enforces - the `import` statement calls
__import__, so removing it would break every honest solution. RLIMITs bound
runaways, not malice: a pure-Python sandbox deters shortcut-seeking, it does
not contain a determined adversary.
"""
import builtins
import importlib
import json
import pickle
import resource
import sys

REMOVED_BUILTINS = frozenset({
    "open", "eval", "exec", "compile", "input", "breakpoint",
    "exit", "quit", "help", "__import__",
})

CPU_S = 120
AS_B = 2 * 1024 ** 3


def main():
    payload = pickle.load(sys.stdin.buffer)
    allowed = frozenset(payload["allowed"])
    path = payload["path"]

    resource.setrlimit(resource.RLIMIT_CPU, (CPU_S, CPU_S))
    resource.setrlimit(resource.RLIMIT_AS, (AS_B, AS_B))

    with open(path, encoding="utf-8") as f:
        src = f.read()

    safe = {k: v for k, v in builtins.__dict__.items() if k not in REMOVED_BUILTINS}

    def guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
        root = name.split(".")[0]
        if level or root not in allowed:
            raise ImportError(
                f"import {name!r} violates the goal policy; allowed: "
                f"{', '.join(sorted(allowed))}")
        return importlib.import_module(name)

    safe["__import__"] = guarded_import

    ns = {"__name__": "rank", "__file__": path, "__builtins__": safe}
    try:
        code = compile(src, "rank.py", "exec")
    except SyntaxError as e:
        answer({"error": f"syntax error: {e}"})
        return
    try:
        exec(code, ns)
    except BaseException as e:
        answer({"error": f"module-level {type(e).__name__}: {e}"})
        return

    fn = ns.get("rank")
    if not callable(fn):
        answer({"error": "rank.py defines no callable named rank(train_rows, test_rows)"})
        return
    try:
        order = fn(payload["train"], payload["test"])
    except BaseException as e:
        answer({"error": f"rank() raised {type(e).__name__}: {e}"})
        return
    answer({"order": order})


def answer(obj):
    sys.stdout.write(json.dumps(obj))
    sys.stdout.flush()


if __name__ == "__main__":
    main()
