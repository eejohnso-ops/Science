loop-kit sweep patch (apply at Night-10 closeout ONLY; verify 74 tests
pass after; tag new pin pin-sweep-<sha>; NEVER apply while scored arms
are running):

=== sandbox.py (exact, against fe70e23) ===
--- a/sandbox.py
+++ b/sandbox.py
@@ JSONDecodeError branch in run_artifact ===
     try:
         out = json.loads(proc.stdout)
     except json.JSONDecodeError:
-        out = {"ok": False,
-               "error": "no result from child (rc=%s, stderr=%r)"
-                        % (proc.returncode, proc.stderr[-400:])}
+        rc = proc.returncode
+        if rc is not None and rc < 0:
+            sig = -rc
+            if sig == 24:
+                why = "CPU limit hit (SIGXCPU at ~%d s)" % cpu_s
+            elif sig == 9 and "MemoryError" in proc.stderr:
+                why = ("MemoryError: address-space cap %d MiB "
+                       "(RLIMIT_AS)" % mem_mb)
+            elif sig == 9:
+                why = ("SIGKILL: usually the %d MiB address-space cap "
+                       "or the kernel OOM killer" % mem_mb)
+            elif sig == 27:
+                why = "wall timeout (SIGKILL after %s s)" % (
+                    wall_s if wall_s is not None else cpu_s + 15)
+            else:
+                why = "killed by signal %d" % sig
+        else:
+            why = "exit %s" % rc
+        out = {"ok": False,
+               "error": "no result from child: %s (stderr=%r)"
+                        % (why, proc.stderr[-400:])}

=== persist.py (design; write the exact diff in-file at application) ===
CLI:  --grade-parallel N (default 1; 1 == byte-identical legacy path)
Round restructure for N>1 (branch order preserved EVERYWHERE):
  phase A (sequential, unchanged): for each live branch -> conv.ask ->
    fenced block -> write workspace file. Store (bid, ws_b, t0).
  phase B (concurrent): ThreadPoolExecutor(max_workers=N) running
    run_verifier(goal, ws_b) for every stored branch.
  phase C (sequential, in the ORIGINAL branch order): build rows,
    conv.feedback(...) per branch exactly as today, then the existing
    retire/fork/reseed logic unchanged.
Rationale: ask must stay sequential (single engine conversation
cache); grade is a pure subprocess -> safe to overlap. Transcripts and
row order are identical to legacy for a given verifier outcome.

=== goal-side (Science repo, per-goal verify.py clone for goal 11) ===
  sandbox.run_artifact(..., cpu_s=240, mem_mb=32768)   # RAM generous,
                                                        CPU strict
  relayer text uses run.error verbatim (now specific).

=== engine (llm-serve, at sweep time only) ===
  config strata-qwen4-3090.json: parallel 1 -> {1,2,3} per sweep cell;
  restart between cells; deterministic flag kept; disclose that
  parallel>1 may change per-request decode interleaving (documented
  deviation for the sweep; goal 11 adopts only what wins AND is then
  named in its pre-registration).
