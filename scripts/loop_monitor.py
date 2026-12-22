#!/usr/bin/env python3
"""Live monitor for loop-kit persist runs: is the GPU kept busy with useful work?

Stdlib only, Linux only (/proc). No goal argument needed: every --every seconds
the sampler

  - finds every running `python persist.py ...` process and reads its argv
    (--goal, --url, --branches, ...), working directory, and stdout file
    (/proc/<pid>/fd/1 - persist prints one line per ask there, live, while
    transcript.jsonl is only rewritten once per round, and the stdout file can
    live anywhere, e.g. results/xmodel/a_run.log);
  - classifies what each run is doing right now:
        model    - persist holds an open TCP connection to its engine's port
        verifier - persist has a child process (the verifier subprocess)
        yield    - persist's last log line is a yield (engine busy elsewhere)
        idle     - none of the above (persist's own overhead, or a stuck loop);
  - polls each engine in use with GET /metrics (live.state) and nvidia-smi;
  - maps each engine to the GPU(s) it runs on: the process listening on the
    engine's port, its descendants, and nvidia-smi --query-compute-apps (so a
    proxy in front of the engine and a multi-GPU engine both resolve); for an
    engine on another host it falls back to /metrics hardware.gpu_pcie_bottleneck.card.

It also lists other CPU jobs: processes working inside this repo or ../loop-kit
that are not a persist run, its graders, the queue daemon, a shell, or a coding
agent. A script and its workers are one job, shown once it has used JOB_MIN_CPU_S
of CPU (at once if scripts/workq.py started it). Jobs are live only, no history:
the queue's status.json and logs are the record.

Samples and the run registry persist under --state-dir, so a restart keeps
history and finished runs stay listed (48 h). One page, refreshing every 5 s:
a card per GPU (utilization, which engine and run task it), then a section per
run (where the time went per minute, score per ask, health flags, asks table).

Usage:
  python3 scripts/loop_monitor.py [--port 8791] [--host 127.0.0.1]
      [--goal goals/<name>]...   also show these goals when no process runs them
      [--engine URL]...          also sample these engines

Read-only: never writes into a goal directory, never signals a process, and
sends no engine request other than GET /metrics.
"""
import argparse
import json
import os
import pathlib
import re
import socket
import statistics
import subprocess
import threading
import time
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PERSIST_DEFAULT_URL = "http://127.0.0.1:8096"   # persist.py's own --url default
KEEP_S = 48 * 3600
CLK = os.sysconf("SC_CLK_TCK")
VALUE_OPTS = {"--goal", "--url", "--iterations", "--wall-s", "--max-tokens", "--min-iterations",
              "--hold-file", "--branches", "--yield-poll-s", "--engine-log", "--workspace",
              "--grade-parallel"}
ROW_RE = re.compile(r"^\s*(\d+) (PASS|fail) score (\S+) reuse (\S+) cache .*? in ([\d.]+)s"
                    r"(?: \[(b\d+)\])?\s*$")

LOCK = threading.Lock()
S = {"samples": [], "runs": {}, "engines": {}, "gpus": [], "pinned": [], "started": time.time(),
     "jobs": [], "jobs_err": None}
QUEUE_FILE = pathlib.Path(__file__).resolve().parent.parent / "results" / "queue" / "status.json"
_ROOT = pathlib.Path(__file__).resolve().parent.parent
JOB_ROOTS = [str(_ROOT), str(_ROOT.parent / "loop-kit")]
JOB_EVERY_S, JOB_RATE_S, JOB_MIN_CPU_S, JOB_STALL_S = 5, 30, 60, 300
JOB_SKIP_COMM = {"bash", "sh", "dash", "zsh", "fish", "tmux", "screen", "ssh", "sudo", "claude",
                 "opencode", "node", "bun", "vim", "nvim", "less", "tail", "watch", "top", "htop"}
JOB_SKIP_SCRIPT = {"loop_monitor.py", "workq.py", "persist.py"}


# ---------------------------------------------------------------- /proc helpers

def _btime():
    with open("/proc/stat") as f:
        for line in f:
            if line.startswith("btime"):
                return int(line.split()[1])
    return 0


BTIME = _btime()


def readlink(p):
    try:
        return os.readlink(p)
    except OSError:
        return None


def proc_table():
    """pid -> (ppid, start_epoch, comm)."""
    out = {}
    for d in os.listdir("/proc"):
        if not d.isdigit():
            continue
        try:
            with open(f"/proc/{d}/stat", "rb") as f:
                st = f.read().decode("utf-8", "replace")
            comm = st[st.index("(") + 1:st.rindex(")")]
            rest = st[st.rindex(")") + 2:].split()
            out[int(d)] = (int(rest[1]), BTIME + int(rest[19]) / CLK, comm)
        except (OSError, ValueError, IndexError):
            continue
    return out


def tcp_table():
    """[(local_port, remote_port, state_hex, inode)] from /proc/net/tcp{,6}."""
    rows = []
    for fn in ("/proc/net/tcp", "/proc/net/tcp6"):
        try:
            with open(fn) as f:
                lines = f.read().splitlines()[1:]
        except OSError:
            continue
        for ln in lines:
            p = ln.split()
            try:
                rows.append((int(p[1].rsplit(":", 1)[1], 16), int(p[2].rsplit(":", 1)[1], 16),
                             p[3], int(p[9])))
            except (IndexError, ValueError):
                pass
    return rows


def socket_inodes(pid):
    s = set()
    try:
        fds = os.listdir(f"/proc/{pid}/fd")
    except OSError:
        return s
    for fd in fds:
        ln = readlink(f"/proc/{pid}/fd/{fd}")
        if ln and ln.startswith("socket:["):
            s.add(int(ln[8:-1]))
    return s


def url_port(url):
    u = urllib.parse.urlsplit(url)
    return u.port or (443 if u.scheme == "https" else 80)


def is_local_host(host):
    try:
        ip = socket.gethostbyname(host)
    except OSError:
        return False
    if ip.startswith("127."):
        return True
    try:
        with socket.socket() as s:
            s.bind((ip, 0))   # only succeeds for an address of this machine
        return True
    except OSError:
        return False


# ---------------------------------------------------------------- discovery

def find_runs(table):
    runs = []
    for pid, (_pp, start, comm) in table.items():
        if not comm.startswith("python"):
            continue
        try:
            with open(f"/proc/{pid}/cmdline", "rb") as f:
                argv = f.read().decode("utf-8", "replace").split("\0")[:-1]
        except OSError:
            continue
        idx = next((k for k, a in enumerate(argv[1:4], 1) if a.endswith("persist.py")), None)
        if idx is None:
            continue
        opts, pos, rest, k = {}, [], argv[idx + 1:], 0
        while k < len(rest):
            t = rest[k]
            if t.startswith("--"):
                name, eq, v = t.partition("=")
                if eq:
                    opts[name] = v
                elif name in VALUE_OPTS and k + 1 < len(rest):
                    opts[name] = rest[k + 1]
                    k += 1
                else:
                    opts[name] = True
            else:
                pos.append(t)
            k += 1
        if (pos and pos[0] != "run") or not isinstance(opts.get("--goal"), str):
            continue
        cwd = readlink(f"/proc/{pid}/cwd") or "/"
        gp = pathlib.Path(opts["--goal"])
        gp = gp if gp.is_absolute() else pathlib.Path(cwd) / gp
        gdir = gp.parent if gp.suffix == ".json" else gp
        out = readlink(f"/proc/{pid}/fd/1")
        log = out if out and out.startswith("/") and os.path.isfile(out) else None

        def num(key, cast):
            try:
                return cast(opts[key])
            except (KeyError, TypeError, ValueError):
                return None
        runs.append({
            "key": f"{pid}-{int(start)}", "pid": pid, "started": start,
            "goal_dir": os.path.normpath(str(gdir)), "name": gdir.name,
            "url": str(opts.get("--url") or PERSIST_DEFAULT_URL).rstrip("/"),
            "branches": num("--branches", int) or 1, "iterations": num("--iterations", int),
            "wall_s": num("--wall-s", float), "resume": bool(opts.get("--resume")),
            "log": log, "argv": " ".join(argv)})
    return runs


def descendants(pid, children):
    out, todo = set(), [pid]
    while todo:
        p = todo.pop()
        for c in children.get(p, []):
            if c not in out:
                out.add(c)
                todo.append(c)
    return out


def proc_argv(pid):
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as f:
            return f.read().decode("utf-8", "replace").split("\0")[:-1]
    except OSError:
        return []


def job_script(argv):
    """Basename of the script a command line runs, else the module, else the program."""
    for k, a in enumerate(argv[1:], 1):
        if a in ("-c", "-m"):
            return f"{os.path.basename(argv[0])} {' '.join(argv[k:k + 2]) if a == '-m' else '-c'}"
        if not a.startswith("-"):
            return os.path.basename(a) if a.endswith((".py", ".sh")) else os.path.basename(argv[0])
    return os.path.basename(argv[0]) if argv else "?"


def cpu_seconds(pid):
    """CPU used by pid plus its already-reaped children, so a pool's total never drops."""
    try:
        with open(f"/proc/{pid}/stat", "rb") as f:
            st = f.read().decode("utf-8", "replace")
        return sum(int(x) for x in st[st.rindex(")") + 2:].split()[11:15]) / CLK
    except (OSError, ValueError, IndexError):
        return 0.0


def mem_bytes(pid):
    """Proportional set size: forked workers share pages, so summing RSS overcounts."""
    try:
        with open(f"/proc/{pid}/smaps_rollup") as f:
            return next((int(ln.split()[1]) * 1024 for ln in f if ln.startswith("Pss:")), 0)
    except (OSError, ValueError):
        return 0


def find_jobs(table, children, hist, now):
    """Non-loop work in JOB_ROOTS, one entry per topmost process. hist is the caller's
    {key: [(t, cpu_s), ...]}, used for the current rate and the stall check."""
    own, skip = {}, set()
    for pid, (_pp, _start, comm) in table.items():
        cwd = readlink(f"/proc/{pid}/cwd")
        if not cwd or not any(cwd == r or cwd.startswith(r + "/") for r in JOB_ROOTS):
            continue
        argv = proc_argv(pid)
        script = job_script(argv)
        if script == "persist.py" and comm.startswith("python"):
            skip |= {pid} | descendants(pid, children)   # graders belong to the run
        elif script == "loop_monitor.py":
            skip |= {pid} | descendants(pid, children)
        elif argv and comm.split(":")[0] not in JOB_SKIP_COMM and script not in JOB_SKIP_SCRIPT:
            own[pid] = (argv, script)
    q, _ = read_json_cached(str(QUEUE_FILE))
    items = (q.get("items") or {}) if isinstance(q, dict) else {}
    queued = {it["pid"]: i for i, it in items.items() if it.get("state") == "running" and it.get("pid")}
    jobs = []
    for pid, (argv, script) in own.items():
        if pid in skip:
            continue
        above, up = [], table[pid][0]
        while up in table and up not in above:
            above.append(up)
            up = table[up][0]
        if any(a in own for a in above):
            continue   # a worker of a job already listed
        item = next((queued[a] for a in [pid] + above if a in queued), None)
        members = {pid} | (descendants(pid, children) - skip)
        cpu, start = sum(cpu_seconds(m) for m in members), table[pid][1]
        key = f"{pid}-{int(start)}"
        h = hist.setdefault(key, [])
        h.append((now, cpu))
        while len(h) > 1 and h[1][0] <= now - JOB_STALL_S:
            h.pop(0)       # keep one sample at or beyond the stall window
        if item is None and cpu < JOB_MIN_CPU_S:
            continue
        ref = next((x for x in reversed(h) if x[0] <= now - JOB_RATE_S), h[0])
        out = readlink(f"/proc/{pid}/fd/1")
        log = out if out and out.startswith("/") and os.path.isfile(out) else None
        try:
            quiet = now - os.stat(log).st_mtime if log else None
        except OSError:
            quiet = None
        jobs.append({
            "key": key, "pid": pid, "name": item or script, "queued": item is not None,
            "argv": " ".join(argv)[:300], "started": start, "procs": len(members),
            "cpu_s": round(cpu, 1), "mem": sum(mem_bytes(m) for m in members),
            "cores": max(0.0, (cpu - ref[1]) / (now - ref[0])) if now > ref[0] else None,
            "log": log, "last_line": last_line(log)[:200] if log else None, "quiet_s": quiet,
            "stalled": now - h[0][0] >= JOB_STALL_S and cpu - h[0][1] < 1
            and (quiet is None or quiet >= JOB_STALL_S)})
    for key in list(hist):
        if hist[key][-1][0] < now:
            del hist[key]
    return sorted(jobs, key=lambda j: j["started"])


def engine_gpus_local(url, table, children, tcp, apps):
    """GPU indices used by the process tree listening on the engine's port, or None."""
    if not is_local_host(urllib.parse.urlsplit(url).hostname or ""):
        return None
    port = url_port(url)
    listen = {ino for lp, _rp, st, ino in tcp if lp == port and st == "0A"}
    if not listen:
        return None
    owner = next((pid for pid in table if listen & socket_inodes(pid)), None)
    if owner is None:
        return None
    tree = {owner} | descendants(owner, children)
    return sorted({apps[p] for p in tree if p in apps})


def nvidia():
    try:
        q = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid,name,utilization.gpu,power.draw,"
                            "memory.used,memory.total", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=5).stdout
        a = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,gpu_uuid",
                            "--format=csv,noheader"], capture_output=True, text=True, timeout=5).stdout
    except (OSError, subprocess.TimeoutExpired):
        return [], {}

    def f(x):
        try:
            return float(x)
        except ValueError:
            return None
    gpus, by_uuid = [], {}
    for line in q.strip().splitlines():
        p = [x.strip() for x in line.split(",")]
        if len(p) == 7 and p[0].isdigit():
            gpus.append({"i": int(p[0]), "name": p[2], "util": f(p[3]), "power": f(p[4]),
                         "mem_used": f(p[5]), "mem_total": f(p[6])})
            by_uuid[p[1]] = int(p[0])
    apps = {}
    for line in a.strip().splitlines():
        p = [x.strip() for x in line.split(",")]
        if len(p) == 2 and p[0].isdigit() and p[1] in by_uuid:
            apps[int(p[0])] = by_uuid[p[1]]
    return gpus, apps


# ---------------------------------------------------------------- run files

_cache = {}


def read_json_cached(path):
    """Parsed JSON, re-read only when mtime/size change (transcripts can be large)."""
    try:
        st = os.stat(path)
    except OSError:
        return None, None
    sig = (st.st_mtime, st.st_size)
    hit = _cache.get(path)
    if hit and hit[0] == sig:
        return hit[1], st.st_mtime
    try:
        with open(path) as f:
            data = json.load(f)
    except (OSError, ValueError):
        data = None
    _cache[path] = (sig, data)
    return data, st.st_mtime


def parse_log(path):
    """(rows, events, last_line, mtime) from this run's part of a persist stdout file."""
    if not path:
        return [], [], None, None
    try:
        mtime = os.stat(path).st_mtime
        with open(path, errors="replace") as f:
            lines = f.read().splitlines()
    except OSError:
        return [], [], None, None
    start = max((k for k, ln in enumerate(lines) if ln.startswith("argv:")), default=0)
    rows, events = [], []
    for ln in lines[start:]:
        m = ROW_RE.match(ln)
        if m:
            try:
                score = float(m.group(3))
            except ValueError:
                score = None
            rows.append({"i": int(m.group(1)), "pass": m.group(2) == "PASS", "score": score,
                         "reuse": float(m.group(4)), "wall_s": float(m.group(5)),
                         "branch": m.group(6)})
        elif ln.strip() and not ln.startswith(("argv:", "goal:", "target ")):
            events.append(ln.strip())
    last = next((ln.strip() for ln in reversed(lines) if ln.strip()), None)
    return rows, events, last, mtime


def last_line(path):
    try:
        with open(path, "rb") as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - 2048))
            tail = f.read().decode("utf-8", "replace").splitlines()
    except OSError:
        return ""
    return next((ln.strip() for ln in reversed(tail) if ln.strip()), "")


# ---------------------------------------------------------------- sampler

def sampler(extra_engines, every, state_dir):
    samples_f = state_dir / "samples.jsonl"
    runs_f = state_dir / "runs.json"
    last_nv = last_map = last_save = last_jobs = 0.0
    job_hist = {}
    mapped = set()
    apps = {}
    while True:
        t = time.time()
        table = proc_table()
        children = {}
        for pid, (pp, _s, _c) in table.items():
            children.setdefault(pp, []).append(pid)
        found = find_runs(table)
        tcp = tcp_table()
        rec = {"t": round(t, 1), "e": {}, "r": {}}

        if t - last_nv >= 5:
            last_nv = t
            gpus, apps = nvidia()
            if gpus:
                rec["g"] = [[g["i"], g["util"], g["power"]] for g in gpus]
                with LOCK:
                    S["gpus"] = gpus

        engines = {r["url"] for r in found} | set(extra_engines)
        remap = t - last_map >= 60 or not engines <= mapped
        if remap:
            last_map, mapped = t, set(engines)
        for u in sorted(engines):
            with LOCK:
                e = S["engines"].setdefault(u, {"url": u, "requests": {}})
            try:
                with urllib.request.urlopen(u + "/metrics", timeout=3) as resp:
                    m = json.loads(resp.read().decode("utf-8"))
                live = m.get("live") or {}
                rec["e"][u] = live.get("state") or "?"
                card = ((m.get("hardware") or {}).get("gpu_pcie_bottleneck") or {}).get("card")
                with LOCK:
                    e.update(err=None, live=live, model=(m.get("engine") or {}).get("model"),
                             card=card, last_ok=t)
                    for q in m.get("requests") or []:
                        if q.get("id") and q["id"] not in e["requests"]:
                            e["requests"][q["id"]] = {k: q.get(k) for k in (
                                "time", "duration_s", "decode_tok_s", "prompt_tokens", "output_tokens")}
            except Exception as ex:   # engine down, restarting, or not strata
                rec["e"][u] = "unreachable"
                with LOCK:
                    e["err"] = str(ex)[:160]
            if remap:
                g = engine_gpus_local(u, table, children, tcp, apps)
                with LOCK:
                    e["gpus_local"] = g

        for r in found:
            port = url_port(r["url"])
            if children.get(r["pid"]):
                ph = "verifier"
            elif socket_inodes(r["pid"]) & {ino for _lp, rp, st, ino in tcp if rp == port and st == "01"}:
                ph = "model"
            elif r["log"] and last_line(r["log"]).startswith("yield:"):
                ph = "yield"
            else:
                ph = "idle"
            rec["r"][r["key"]] = ph

        if t - last_jobs >= JOB_EVERY_S:
            last_jobs = t
            try:
                jobs, err = find_jobs(table, children, job_hist, t), None
            except Exception as ex:   # an extra panel must never stop run sampling
                jobs, err = [], f"{type(ex).__name__}: {ex}"[:200]
            with LOCK:
                S["jobs"], S["jobs_err"] = jobs, err

        with LOCK:
            live_keys = set()
            for r in found:
                live_keys.add(r["key"])
                cur = S["runs"].setdefault(r["key"], {"seen": {}})
                cur.update(r, alive=True, ended=None, last_seen=t, phase=rec["r"][r["key"]])
            for k, cur in S["runs"].items():
                if cur.get("alive") and k not in live_keys:
                    cur.update(alive=False, ended=t, phase=None)
            for k in list(S["runs"]):
                if (S["runs"][k].get("last_seen") or 0) < t - KEEP_S:
                    del S["runs"][k]
            run_list = [dict(v) for v in S["runs"].values() if v.get("alive")]
        for r in run_list:   # first time each ask appeared (stdout is per ask)
            rows = parse_log(r.get("log"))[0]
            if not rows:
                tr, _ = read_json_cached(os.path.join(r["goal_dir"], "transcript.jsonl"))
                rows = (tr.get("iterations") or []) if isinstance(tr, dict) else []
            with LOCK:
                cur = S["runs"][r["key"]]
                first = not cur.get("baselined")   # asks already there at discovery: time unknown
                for row in rows:
                    cur["seen"].setdefault(row_key(row), None if first else round(t))
                cur["baselined"] = True

        with LOCK:
            S["samples"].append(rec)
            while S["samples"] and S["samples"][0]["t"] < t - KEEP_S:
                S["samples"].pop(0)
            snap_runs = json.dumps(S["runs"]) if t - last_save >= 15 else None
        try:
            with samples_f.open("a") as f:
                f.write(json.dumps(rec, separators=(",", ":")) + "\n")
            if snap_runs is not None:
                last_save = t
                tmp = runs_f.with_suffix(".tmp")
                tmp.write_text(snap_runs)
                tmp.replace(runs_f)
        except OSError:
            pass
        time.sleep(max(0.2, every - (time.time() - t)))


def load_state(state_dir):
    cut = time.time() - KEEP_S
    sf = state_dir / "samples.jsonl"
    if sf.exists():
        kept = []
        with sf.open() as f:
            for line in f:
                try:
                    rec = json.loads(line)
                except ValueError:
                    continue
                if rec.get("t", 0) >= cut and "r" in rec:
                    kept.append(rec)
        S["samples"] = kept
        if sf.stat().st_size > 64 << 20:   # compact once it grows past 64 MiB
            tmp = sf.with_suffix(".tmp")
            tmp.write_text("".join(json.dumps(r, separators=(",", ":")) + "\n" for r in kept))
            tmp.replace(sf)
    if S["samples"]:
        S["started"] = S["samples"][0]["t"]
    rf = state_dir / "runs.json"
    if rf.exists():
        try:
            runs = json.loads(rf.read_text())
        except ValueError:
            runs = {}
        for r in runs.values():
            if r.get("alive"):   # the sampler re-finds the live ones on its first pass
                r.update(alive=False, ended=r.get("last_seen"), phase=None)
        S["runs"] = {k: v for k, v in runs.items() if (v.get("last_seen") or 0) >= cut}


# ---------------------------------------------------------------- snapshot

def bucket_size(span):
    for b in (60, 120, 300, 600, 900, 1800):
        if span / b <= 240:
            return b
    return 3600


def row_key(row):
    return f"{row.get('i')}:{row.get('branch') or ''}"


def run_view(r, samples, engines, now):
    gdir = pathlib.Path(r["goal_dir"])
    goal, _ = read_json_cached(str(gdir / "goal.json"))
    goal = goal if isinstance(goal, dict) else {}
    tr, tr_mtime = read_json_cached(str(gdir / "transcript.jsonl"))
    tr = tr if isinstance(tr, dict) else {}
    best, _ = read_json_cached(str(gdir / "best" / "meta.json"))
    log_rows, events, last, log_mtime = parse_log(r.get("log"))
    # keyed by (i, branch): under --grade-parallel persist stamps every row of a
    # round with the same i (the end-of-round ask count), so i alone collapses a round
    rows = {row_key(row): {k: row.get(k) for k in ("i", "branch", "round", "score", "pass",
                                                     "wall_s", "reuse")}
            for row in (tr.get("iterations") or [])}
    for row in log_rows:          # stdout is per ask; the transcript lags a round
        rows.setdefault(row_key(row), row)
    seen = r.get("seen") or {}
    rows = [dict(v, seen=seen.get(k)) for k, v in
            sorted(rows.items(), key=lambda kv: (kv[1].get("i") or 0, kv[1].get("branch") or ""))]
    live_branches = [b.get("id") for b in tr["branches"]] if isinstance(tr.get("branches"), list) else None

    budget = goal.get("budget") or {}
    iters = r.get("iterations") or budget.get("iterations")
    wall = r.get("wall_s") or budget.get("wall_s")
    started = r.get("started") or now
    end = r.get("ended") or now
    t0 = max(started, now - KEEP_S)
    bs = bucket_size(max(60.0, end - t0))
    bk, tot, last15 = {}, {}, {}
    for s in samples:
        ph = s["r"].get(r["key"])
        if ph is None:
            continue
        tot[ph] = tot.get(ph, 0) + 1
        if s["t"] >= now - 900:
            last15[ph] = last15.get(ph, 0) + 1
        b = int(s["t"] // bs) * bs
        d = bk.setdefault(b, {"t": b, "n": 0})
        d["n"] += 1
        d[ph] = d.get(ph, 0) + 1
    minutes = [{"t": d["t"], "model": d.get("model", 0) / d["n"], "verifier": d.get("verifier", 0) / d["n"],
                "yield": d.get("yield", 0) / d["n"]} for _b, d in sorted(bk.items())]

    def frac(c):
        n = sum(c.values())
        return {k: c.get(k, 0) / n for k in ("model", "verifier", "yield", "idle")} if n else None

    e = engines.get(r.get("url")) or {}
    eng_states = [s["e"].get(r["url"]) for s in samples if s["t"] >= now - 900 and r.get("url") in s["e"]]
    eng_states = [x for x in eng_states if x != "unreachable"]
    reqs = [q for q in (e.get("requests") or {}).values()
            if (q.get("time") or 0) >= now - 900 and q.get("decode_tok_s")]
    gpus = e.get("gpus_local")
    gpu_src = "process tree" if gpus else None
    if not gpus and e.get("card") is not None:
        gpus, gpu_src = [e["card"]], "/metrics card"

    flags = []
    if r.get("alive"):
        if not gdir.exists():
            flags.append(["info", "Goal directory not created yet."])
        if live_branches == [] and (r.get("branches") or 1) > 1:
            why = " (each was past context_ceiling)" if any("context_ceiling - dropped" in x for x in events[-6:]) else ""
            ends = (f" It will only stop on its wall-clock budget, at "
                    f"{time.strftime('%H:%M', time.localtime(started + wall))}.") if wall else ""
            flags.append(["critical", f"No live branches: every branch was dropped{why}. persist keeps "
                                      f"looping without asking the model.{ends}"])
        if e.get("err") and (now - (e.get("last_ok") or 0)) > 10:
            flags.append(["critical", f"Engine unreachable: {e['err']}"])
        walls = [x["wall_s"] for x in rows[-10:] if x.get("wall_s")]
        thresh = max(600.0, 3 * statistics.median(walls)) if walls else 900.0
        last_ask = max([x["seen"] for x in rows if x.get("seen")] + [log_mtime or 0, started])
        if r.get("phase") != "verifier" and now - last_ask > thresh:
            flags.append(["warning", f"No new ask for {int((now - last_ask) // 60)} min."])
        f15 = frac(last15)
        if f15 and sum(last15.values()) >= 60 and f15["idle"] >= 0.5:
            flags.append(["warning", f"Neither waiting on the model nor running the verifier for "
                                     f"{f15['idle'] * 100:.0f}% of the last 15 min."])
        if r.get("phase") == "yield":
            flags.append(["info", "Yielding: the engine is busy with other work."])
    return {
        "key": r["key"], "name": r.get("name"), "goal_dir": r["goal_dir"], "goal_exists": gdir.exists(),
        "pid": r.get("pid"), "alive": r.get("alive"), "started": r.get("started"), "ended": r.get("ended"),
        "url": r.get("url"), "log": r.get("log"), "branches": r.get("branches"), "argv": r.get("argv"),
        "phase": r.get("phase"), "model": goal.get("model"), "objective": goal.get("objective"),
        "engine_model": e.get("model"), "engine_state": (e.get("live") or {}).get("state"),
        "engine_busy_15m": (sum(1 for x in eng_states if x not in ("idle", None)) / len(eng_states))
        if eng_states else None,
        "tok_s_15m": (sum(q["decode_tok_s"] for q in reqs) / len(reqs)) if reqs else None,
        "gpus": gpus, "gpu_src": gpu_src, "budget_iters": iters, "budget_wall_s": wall,
        "wall_end": (started + wall) if wall and r.get("started") else None, "transcript_mtime": tr_mtime,
        "live_branches": live_branches, "log_mtime": log_mtime, "rows": rows, "events": events[-10:], "last_line": last,
        "best": best if isinstance(best, dict) else None, "minutes": minutes, "bucket_s": bs,
        "frac_15m": frac(last15), "frac_all": frac(tot), "flags": flags,
    }


def snapshot():
    now = time.time()
    q, _ = read_json_cached(str(QUEUE_FILE)) if QUEUE_FILE.exists() else (None, None)
    with LOCK:
        samples = list(S["samples"])
        runs = [dict(v) for v in S["runs"].values()]
        engines = {u: dict(e, requests=dict(e.get("requests") or {})) for u, e in S["engines"].items()}
        gpus = list(S["gpus"])
        pinned = list(S["pinned"])
        jobs, jobs_err = list(S["jobs"]), S["jobs_err"]
        started = S["started"]
    known = {r["goal_dir"] for r in runs}
    for g in pinned:
        if g not in known:
            runs.append({"key": "goal:" + g, "name": os.path.basename(g), "goal_dir": g, "alive": None,
                         "url": None, "seen": {}})
    views = [run_view(r, samples, engines, now) for r in runs]
    views.sort(key=lambda v: (v["alive"] is False, -(v["started"] or 0)))

    t0 = max(started, now - 6 * 3600)
    bs = bucket_size(now - t0)
    gb = {}
    for s in samples:
        if s["t"] < t0 or "g" not in s:
            continue
        b = int(s["t"] // bs) * bs
        for i, u, _p in s["g"]:
            if u is not None:
                gb.setdefault(i, {}).setdefault(b, []).append(u)
    out_gpus = []
    for g in gpus:
        tasked = []
        for u, e in engines.items():
            eg = e.get("gpus_local") or ([e["card"]] if e.get("card") is not None else [])
            if g["i"] in eg:
                names = [v["name"] for v in views if v["alive"] and v["url"] == u]
                tasked.append({"engine": u, "model": e.get("model"), "runs": names,
                               "state": "unreachable" if e.get("err") else (e.get("live") or {}).get("state")})
        out_gpus.append(dict(g, tasked=tasked, minutes=[[b, sum(v) / len(v)] for b, v in
                                                         sorted(gb.get(g["i"], {}).items())]))
    return {"now": now, "monitor_started": started, "gpus": out_gpus, "runs": views,
            "queue": q if isinstance(q, dict) else None,
            "jobs": jobs, "jobs_err": jobs_err, "ncpu": os.cpu_count(), "load1": os.getloadavg()[0],
            "n_alive": sum(1 for v in views if v["alive"])}


# ---------------------------------------------------------------- page

PAGE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>loop monitor</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
.viz-root{color-scheme:light;--surface-0:#f6f6f4;--surface-1:#ffffff;--text-primary:#191919;
 --text-secondary:#666666;--grid:#e6e6e6;--axis:#bdbdbd;--series-1:#257de0;--series-2:#f47230;
 --good:#0a7d1f;--warning:#a86b00;--critical:#c62828}
@media (prefers-color-scheme:dark){:root:where(:not([data-theme="light"])) .viz-root{color-scheme:dark;
 --surface-0:#111111;--surface-1:#191919;--text-primary:#efefef;--text-secondary:#9c9c9c;--grid:#2b2b2b;
 --axis:#4a4a4a;--series-1:#338ced;--series-2:#e76624;--good:#3fbf55;--warning:#fbb315;--critical:#ef6b6b}}
:root[data-theme="dark"] .viz-root{color-scheme:dark;--surface-0:#111111;--surface-1:#191919;
 --text-primary:#efefef;--text-secondary:#9c9c9c;--grid:#2b2b2b;--axis:#4a4a4a;--series-1:#338ced;
 --series-2:#e76624;--good:#3fbf55;--warning:#fbb315;--critical:#ef6b6b}
body{margin:0}
.viz-root{background:var(--surface-0);color:var(--text-primary);font:14px/1.4 system-ui,sans-serif;
 min-height:100vh;padding:20px 24px;box-sizing:border-box}
h1{font-size:18px;margin:0 0 2px}.sub{color:var(--text-secondary);font-size:13px}
h2.sec{font-size:13px;font-weight:600;color:var(--text-secondary);text-transform:uppercase;letter-spacing:.04em;margin:18px 0 8px}
.gpus{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:12px}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px;margin:10px 0 12px}
.tile,.card{background:var(--surface-1);border-radius:10px;padding:14px 16px}
.k{color:var(--text-secondary);font-size:12px}.v{font-size:26px;font-weight:600;margin-top:2px}
.n{color:var(--text-secondary);font-size:12px;margin-top:2px}
.run{border-top:1px solid var(--grid);padding-top:14px;margin-top:18px}
.runhead{display:flex;gap:10px;align-items:baseline;flex-wrap:wrap}.runhead h3{font-size:17px;margin:0}
.meta{color:var(--text-secondary);font-size:12px;margin-top:3px;word-break:break-word}
.pill{font-size:12px;padding:1px 8px;border-radius:9px;border:1px solid var(--axis);color:var(--text-primary)}
.flag{font-size:13px;margin-top:6px}.flag b{margin-right:4px}
.flag.critical b{color:var(--critical)}.flag.warning b{color:var(--warning)}.flag.info b{color:var(--text-secondary)}
.grid2{display:grid;grid-template-columns:repeat(auto-fit,minmax(460px,1fr));gap:12px;margin-bottom:12px}
.card h4{font-size:14px;margin:0 0 2px}.card .d{color:var(--text-secondary);font-size:12px;margin-bottom:6px}
svg{display:block;width:100%;height:200px;overflow:visible}svg.spark{height:64px;margin-top:6px}
svg text{fill:var(--text-secondary);font-size:11px}
.legend{display:flex;gap:14px;flex-wrap:wrap;font-size:12px;color:var(--text-secondary);margin-top:4px}
.sw{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:5px;vertical-align:-1px;box-sizing:border-box}
.tip{position:fixed;pointer-events:none;background:var(--surface-1);color:var(--text-primary);
 border:1px solid var(--axis);border-radius:6px;padding:6px 8px;font-size:12px;display:none;z-index:9;
 box-shadow:0 2px 8px rgba(0,0,0,.15)}
table{border-collapse:collapse;width:100%;font-size:12px;font-variant-numeric:tabular-nums}
th,td{text-align:right;padding:3px 8px;border-bottom:1px solid var(--grid)}th{color:var(--text-secondary);font-weight:500}
td:first-child,th:first-child{text-align:left}.ok{color:var(--good)}.bad{color:var(--text-secondary)}
.tablewrap{max-height:300px;overflow:auto}
.ev{font:12px/1.5 ui-monospace,monospace;color:var(--text-secondary);white-space:pre-wrap;max-height:300px;overflow:auto}
details>summary{cursor:pointer;color:var(--text-secondary);font-size:13px;margin:18px 0 6px}
button{background:var(--surface-1);color:var(--text-primary);border:1px solid var(--axis);border-radius:6px;
 padding:3px 10px;font:inherit;font-size:12px;cursor:pointer}
.none{color:var(--text-secondary);font-size:13px}
</style></head>
<body><div class="viz-root">
<div style="display:flex;justify-content:space-between;align-items:flex-start;gap:12px">
 <div><h1>loop monitor</h1><div class="sub" id="sub"></div></div>
 <button id="theme" aria-label="Toggle light/dark">Theme</button>
</div>
<h2 class="sec">GPUs</h2><div class="gpus" id="gpus"></div>
<h2 class="sec">Work queue</h2><div id="queue"></div>
<h2 class="sec">CPU jobs</h2><div id="jobs"></div>
<h2 class="sec">Runs</h2><div id="runs"></div>
<details id="pastwrap"><summary id="pastsum">Finished runs</summary><div id="past"></div></details>
<div class="tip" id="tip"></div>
</div>
<script>
const $=id=>document.getElementById(id), NS="http://www.w3.org/2000/svg";
const css=v=>getComputedStyle(document.querySelector('.viz-root')).getPropertyValue(v).trim();
$('theme').onclick=()=>{const r=document.documentElement,d=r.dataset.theme||
 (matchMedia('(prefers-color-scheme: dark)').matches?'dark':'light');r.dataset.theme=d==='dark'?'light':'dark';draw(last)};
const fmtT=t=>t==null?'–':new Date(t*1000).toLocaleTimeString([], {hour:'2-digit',minute:'2-digit'});
const pct=x=>x==null?'–':(100*x).toFixed(0)+'%';
const dur=s=>{if(s==null)return'–';s=Math.max(0,s);const h=Math.floor(s/3600),m=Math.floor(s%3600/60);return h?`${h}h ${m}m`:`${m}m`};
const esc=s=>String(s??'').replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
function el(tag,a,p){const e=document.createElementNS(NS,tag);for(const k in a)e.setAttribute(k,a[k]);if(p)p.appendChild(e);return e}
const tip=$('tip');
function showTip(ev,html){tip.innerHTML=html;tip.style.display='block';
 const x=Math.min(ev.clientX+12,innerWidth-tip.offsetWidth-8);tip.style.left=x+'px';tip.style.top=(ev.clientY+12)+'px'}
function hideTip(){tip.style.display='none'}

function frame(svg,xs,ylo,yhi,yfmt,xfmt,o={}){
 svg.innerHTML='';const W=svg.clientWidth||600,H=svg.clientHeight||200,L=o.L??44,R=12,T=8,B=o.B??22;
 let x0=Math.min(...xs),x1=Math.max(...xs);if(o.pad){x0-=o.pad;x1+=o.pad}
 const X=v=>L+(W-L-R)*(x1===x0?0.5:(v-x0)/(x1-x0)),Y=v=>T+(H-T-B)*(1-(v-ylo)/(yhi-ylo));
 const nt=o.yt??4;for(let k=0;k<=nt;k++){const v=ylo+(yhi-ylo)*k/nt;
  el('line',{x1:L,x2:W-R,y1:Y(v),y2:Y(v),stroke:css('--grid'),'stroke-width':1},svg);
  const t=el('text',{x:L-6,y:Y(v)+4,'text-anchor':'end'},svg);t.textContent=yfmt(v)}
 if(B>10){const n=Math.min(6,xs.length);for(let k=0;k<n;k++){const v=x0+(x1-x0)*k/Math.max(1,n-1);
  const t=el('text',{x:X(v),y:H-5,'text-anchor':k===0?'start':k===n-1?'end':'middle'},svg);t.textContent=xfmt(v)}}
 el('line',{x1:L,x2:W-R,y1:Y(ylo),y2:Y(ylo),stroke:css('--axis'),'stroke-width':1},svg);
 return {X,Y,W,H,L,R,T,B}
}
function empty(svg,msg){svg.innerHTML='';const t=el('text',{x:12,y:24},svg);t.textContent=msg}
function hover(svg,f,xs,html){const g=el('line',{y1:f.T,y2:f.H-f.B,stroke:css('--axis'),'stroke-width':1,visibility:'hidden'},svg);
 svg.onmousemove=ev=>{const r=svg.getBoundingClientRect(),px=ev.clientX-r.left;let k=0,bd=1e9;
  xs.forEach((v,i)=>{const dd=Math.abs(f.X(v)-px);if(dd<bd){bd=dd;k=i}});
  g.setAttribute('x1',f.X(xs[k]));g.setAttribute('x2',f.X(xs[k]));g.setAttribute('visibility','visible');showTip(ev,html(k))};
 svg.onmouseleave=()=>{g.setAttribute('visibility','hidden');hideTip()}}

// ---- GPUs
function drawGpus(d){
 $('gpus').innerHTML=d.gpus.length?d.gpus.map(g=>{
  const t=g.tasked.length?g.tasked.map(x=>`${esc(x.model||'engine')} at ${esc(x.engine.replace(/^https?:\/\//,''))} · ${esc(x.state||'–')}`+
   (x.runs.length?` · run${x.runs.length>1?'s':''} ${x.runs.map(esc).join(', ')}`:' · no live run')).join('<br>'):'Not tasked by any engine a run uses.';
  return `<div class="card"><div class="k">GPU ${g.i} · ${esc(g.name)}</div>
   <div class="v">${g.util==null?'–':g.util.toFixed(0)+'%'}</div>
   <div class="n">${g.power==null?'':g.power.toFixed(0)+' W · '}${g.mem_used==null?'':(g.mem_used/1024).toFixed(1)+' / '+(g.mem_total/1024).toFixed(0)+' GiB'}</div>
   <div class="n" style="margin-top:6px;color:var(--text-primary)">${t}</div>
   <svg class="spark" id="gs_${g.i}" role="img" aria-label="GPU ${g.i} utilization"></svg></div>`}).join('')
  :'<div class="none">nvidia-smi returned nothing.</div>';
 for(const g of d.gpus){const svg=$('gs_'+g.i),m=g.minutes;if(!m.length){empty(svg,'No samples yet.');continue}
  const f=frame(svg,m.map(r=>r[0]),0,100,v=>v.toFixed(0)+'%',fmtT,{yt:2,B:4,L:34});
  el('polyline',{points:m.map(r=>`${f.X(r[0])},${f.Y(r[1])}`).join(' '),fill:'none',stroke:css('--series-1'),
   'stroke-width':2,'stroke-linejoin':'round'},svg);
  hover(svg,f,m.map(r=>r[0]),k=>`${fmtT(m[k][0])}<br>util <b>${m[k][1].toFixed(0)}%</b>`)}}

// ---- work queue
function drawQueue(d){
 const q=d.queue, box=$('queue');
 if(!q||!q.items){box.innerHTML='<div class="none">No work queue (scripts/workq.py --run starts one; status appears here).</div>';return}
 const items=Object.values(q.items), done=items.filter(x=>x.state==='done').length;
 const run=items.find(x=>x.state==='running'), nxt=items.find(x=>x.state==='queued');
 const live=run&&run.started?dur(d.now-new Date(run.started).getTime()/1000):null;
 const tiles=[['Chain',`${done} / ${items.length} done`,q.daemon_pid?`daemon pid ${q.daemon_pid}`:(q.note||'daemon not running')],
  ['Running',run?run.id:'–',run?`${dur(d.now-new Date(run.started).getTime()/1000)} so far · pid ${run.pid}`:(nxt?`next: ${nxt.id}`:'idle')],
  ['Last word',run?(run.last_line||'…').slice(0,60):'–',run?fmtT(new Date(run.updated||run.started).getTime()/1000):'']];
 const pill=s=>({done:'ok',failed:'bad',interrupted:'bad',running:'',queued:''}[s]||'')==='ok'
  ?`<span class="pill" style="color:var(--good)">done</span>`
  :s==='failed'||s==='interrupted'?`<span class="pill" style="color:var(--critical)">${s}</span>`
  :s==='running'?`<span class="pill" style="color:var(--series-1)">running</span>`:`<span class="pill">${s}</span>`;
 box.innerHTML=`<div class="tiles">`+tiles.map(([a,b,c])=>`<div class="tile"><div class="k">${a}</div><div class="v" style="font-size:18px">${esc(b)}</div><div class="n">${esc(c)}</div></div>`).join('')+
  `</div><div class="tablewrap"><table><tr><th>item</th><th>title</th><th>state</th><th>started</th><th>ended</th><th>exit</th><th>last log line</th></tr>`+
  [...items].reverse().map(x=>`<tr><td>${esc(x.id)}</td><td style="text-align:left">${esc(x.title)}</td><td>${pill(x.state)}</td>`+
   `<td>${fmtT(x.started?new Date(x.started).getTime()/1000:null)}</td><td>${fmtT(x.ended?new Date(x.ended).getTime()/1000:null)}</td>`+
   `<td class="${x.exit===0?'ok':x.exit!=null?'bad':''}">${x.exit??''}</td>`+
   `<td style="text-align:left;color:var(--text-secondary)">${esc((x.last_line||'').slice(0,110))}</td></tr>`).join('')+`</table></div>`}

// ---- CPU jobs outside the loops
function drawJobs(d){
 const box=$('jobs'),J=d.jobs||[],live=d.runs.filter(r=>r.alive).map(r=>r.name);
 const flag=(lv,t)=>`<div class="flag ${lv}"><b>${lv==='warning'?'▲ Warning:':'ℹ'}</b>${esc(t)}</div>`;
 let h=d.jobs_err?flag('warning','CPU job scan failed: '+d.jobs_err):'';
 for(const j of J)if(j.stalled)h+=flag('warning',`${j.name} (pid ${j.pid}): no CPU use${j.log?' and no new output':''} for 5 min. Stuck, or waiting on something such as a download.`);
 const used=J.reduce((a,j)=>a+(j.cores||0),0);
 if(live.length&&used>=1)h+=flag(d.load1>=0.75*d.ncpu?'warning':'info',`Sharing the CPU with ${live.join(', ')}: these jobs use ${used.toFixed(1)} of ${d.ncpu} cores (load ${d.load1.toFixed(1)}). Grading may slow down.`);
 if(!J.length){box.innerHTML=h+'<div class="none">No other CPU jobs in Science or loop-kit. Ad hoc jobs appear after 1 min of CPU use.</div>';return}
 box.innerHTML=h+`<div class="tablewrap"><table><tr><th>job</th><th>source</th><th>running</th><th>cores now</th><th>CPU used</th><th>memory</th><th>processes</th><th>last log line</th></tr>`+
  J.map(j=>`<tr title="${esc(j.argv)}"><td>${esc(j.name)}</td><td>${j.queued?'queue':'ad hoc'}</td><td>${dur(d.now-j.started)}</td>`+
   `<td>${j.cores==null?'–':j.cores.toFixed(1)}</td><td>${dur(j.cpu_s)}</td><td>${(j.mem/2**30).toFixed(1)} GiB</td><td>${j.procs}</td>`+
   `<td style="text-align:left;color:var(--text-secondary)">${esc(j.log?(j.last_line||'').slice(0,110)||'(empty)':'output is not a file')}</td></tr>`).join('')+`</table></div>`}

// ---- runs
const PH={model:'waiting on the model',verifier:'running the verifier',yield:'yielding to other engine work',idle:'neither (persist overhead or stuck)'};
function skeleton(k){const s=document.createElement('div');s.className='run';s.id='run_'+k;s.innerHTML=`
 <div class="runhead"><h3 id="${k}_name"></h3><span class="pill" id="${k}_pill"></span></div>
 <div class="meta" id="${k}_meta"></div><div id="${k}_flags"></div>
 <div class="tiles" id="${k}_tiles"></div>
 <div class="grid2">
  <div class="card"><h4>Where the time went</h4><div class="d" id="${k}_td"></div>
   <svg id="${k}_time" role="img" aria-label="Time split per bucket"></svg>
   <div class="legend"><span><span class="sw" style="background:var(--series-1)"></span>waiting on the model</span>
    <span><span class="sw" style="background:var(--series-2)"></span>running the verifier</span>
    <span>empty = neither</span></div></div>
  <div class="card"><h4>Score per ask</h4><div class="d">Verifier SCORE (1.0 = pass) and best so far. Asks scoring 0 or nothing sit on the bottom line.</div>
   <svg id="${k}_score" role="img" aria-label="Score per ask"></svg>
   <div class="legend"><span><span class="sw" style="background:var(--series-1)"></span>ask score</span>
    <span><span class="sw" style="background:var(--series-2)"></span>best so far</span>
    <span><span class="sw" style="border:1.5px solid var(--text-secondary);background:none;border-radius:50%"></span>0 or no score</span></div></div>
 </div>
 <div class="grid2">
  <div class="card"><h4>Asks</h4><div class="d">From the run's stdout (per ask) and transcript.jsonl (per round). Seen = when the monitor first saw it.</div>
   <div class="tablewrap"><table id="${k}_tbl"></table></div></div>
  <div class="card"><h4>Recent events</h4><div class="d" id="${k}_logp"></div><div class="ev" id="${k}_ev"></div></div>
 </div>`;return s}

function drawTime(k,r){const svg=$(k+'_time'),m=r.minutes;
 $(k+'_td').textContent=`Share of each ${r.bucket_s>=3600?r.bucket_s/3600+' h':r.bucket_s/60+' min'} bucket, sampled every 2 s. The gap above the bars is time doing neither.`;
 if(!m.length)return empty(svg,'No samples for this run yet.');
 const f=frame(svg,m.map(x=>x.t),0,1,v=>(100*v).toFixed(0)+'%',fmtT,{pad:r.bucket_s/2});
 const bw=Math.min(24,Math.max(1,(f.X(m[0].t+r.bucket_s)-f.X(m[0].t))-2));
 for(const x of m){const xl=f.X(x.t)-bw/2;let base=0;
  for(const [key,col] of [['model','--series-1'],['verifier','--series-2']]){const v=x[key];if(!v)continue;
   const y=f.Y(base+v),h=f.Y(base)-y-(base>0?2:0);if(h>0.5)el('rect',{x:xl,y,width:bw,height:h,rx:Math.min(2,bw/2),fill:css(col)},svg);base+=v}}
 hover(svg,f,m.map(x=>x.t),i=>{const x=m[i];return `${fmtT(x.t)}<br>model <b>${pct(x.model)}</b><br>verifier <b>${pct(x.verifier)}</b>`+
  (x.yield?`<br>yield ${pct(x.yield)}`:'')+`<br>neither ${pct(Math.max(0,1-x.model-x.verifier-x.yield))}`})}

function drawScore(k,r){const svg=$(k+'_score'),rows=r.rows;
 if(!rows.length)return empty(svg,'No asks yet.');
 const pos=rows.filter(x=>x.score>0).map(x=>x.score),hi=Math.max(1,...pos);
 const lo0=pos.length?Math.min(...pos):0,lo=pos.length?Math.max(0,lo0-0.1*Math.max(hi-lo0,0.01)):0;
 const f=frame(svg,rows.map(x=>x.i),lo,hi,v=>v.toFixed(hi-lo<0.05?3:2),v=>'ask '+Math.round(v),{pad:0.5});
 el('line',{x1:f.L,x2:f.W-f.R,y1:f.Y(1),y2:f.Y(1),stroke:css('--axis'),'stroke-dasharray':'4 3'},svg);
 const pl=el('text',{x:f.W-f.R,y:f.Y(1)-4,'text-anchor':'end'},svg);pl.textContent='pass';
 let b=-Infinity;const best=rows.map(x=>(b=Math.max(b,x.score??-Infinity)));
 const bp=rows.map((x,j)=>isFinite(best[j])&&best[j]>=lo&&best[j]>0?`${f.X(x.i)},${f.Y(best[j])}`:null).filter(Boolean);
 if(bp.length)el('polyline',{points:bp.join(' '),fill:'none',stroke:css('--series-2'),'stroke-width':2,'stroke-linejoin':'round'},svg);
 for(const x of rows){if(x.score>0&&x.score>=lo)el('circle',{cx:f.X(x.i),cy:f.Y(x.score),r:4,fill:css('--series-1'),stroke:css('--surface-1'),'stroke-width':2},svg);
  else el('circle',{cx:f.X(x.i),cy:f.Y(lo),r:3.5,fill:css('--surface-1'),stroke:css('--text-secondary'),'stroke-width':1.5},svg)}
 hover(svg,f,rows.map(x=>x.i),j=>{const x=rows[j];return `ask ${x.i}${x.branch?' · '+x.branch:''}${x.round!=null?' · round '+x.round:''}<br>score <b>${x.score??'none'}</b>${x.pass?' (pass)':''}`+
  `<br>best so far ${isFinite(best[j])?best[j]:'–'}<br>wall ${x.wall_s??'–'} s`})}

function updRun(k,r,now){
 $(k+'_name').textContent=r.name;
 const st=r.alive?(PH[r.phase]||'starting'):r.alive===false?'exited '+fmtT(r.ended):'no process';
 $(k+'_pill').textContent=r.alive?'● live · '+st:st;
 const g=r.gpus&&r.gpus.length?`GPU ${r.gpus.join('+')}`:'GPU unknown';
 $(k+'_meta').innerHTML=[r.model||r.engine_model, r.url?`engine ${r.url} (${r.engine_model||'?'}, ${g}${r.gpu_src?' via '+r.gpu_src:''})`:null,
  r.pid?`pid ${r.pid}, started ${fmtT(r.started)}`:null, r.branches>1?`${r.branches} branches`+(r.live_branches?` (live: ${r.live_branches.join(' ')||'none'})`:''):null,
  r.wall_end?`wall budget ends ${fmtT(r.wall_end)}`:null].filter(Boolean).map(esc).join(' · ')+
  (r.objective?`<br>${esc(r.objective)}`:'')+`<br>${esc(r.goal_dir)}${r.goal_exists?'':' (not created yet)'}`;
 $(k+'_flags').innerHTML=r.flags.map(([lv,t])=>`<div class="flag ${lv}"><b>${lv==='critical'?'✖ Problem:':lv==='warning'?'▲ Warning:':'ℹ'}</b>${esc(t)}</div>`).join('');
 const rows=r.rows,used=rows.length,f15=r.frac_15m,fa=r.frac_all;
 const sc=rows.filter(x=>x.score!=null).map(x=>x.score),bs=sc.length?Math.max(...sc):null,np=rows.filter(x=>x.pass).length;
 const seenT=rows.map(x=>x.seen).filter(Boolean),lastAsk=seenT.length?Math.max(...seenT):null;
 const T=[
  ['Useful time, last 15 min',f15?pct(f15.model+f15.verifier):'–',f15?`model ${pct(f15.model)} · verifier ${pct(f15.verifier)}`:'no samples in the last 15 min'],
  ['Useful time, whole run',fa?pct(fa.model+fa.verifier):'–',fa?`model ${pct(fa.model)} · verifier ${pct(fa.verifier)} (monitored part)`:''],
  ['Engine busy, last 15 min',pct(r.engine_busy_15m),`all clients · now ${esc(r.engine_state||'–')}${r.tok_s_15m?` · ${r.tok_s_15m.toFixed(0)} tok/s`:''}`],
  ['Asks',r.budget_iters?`${used} / ${r.budget_iters}`:`${used}`,lastAsk?`last new ask ${dur(now-lastAsk)} ago`:r.log_mtime?`log last written ${dur(now-r.log_mtime)} ago`:'last ask time unknown'],
  ['Best score',bs==null?'–':bs.toFixed(4),`${np} passing ask${np===1?'':'s'}${r.best&&r.best.i?` · best file: ask ${r.best.i}`:''}`]];
 $(k+'_tiles').innerHTML=T.map(([a,b,c])=>`<div class="tile"><div class="k">${a}</div><div class="v">${b}</div><div class="n">${c}</div></div>`).join('');
 drawTime(k,r);drawScore(k,r);
 $(k+'_tbl').innerHTML='<tr><th>ask</th><th>branch</th><th>round</th><th>score</th><th>result</th><th>wall s</th><th>reuse</th><th>seen</th></tr>'+
  [...rows].reverse().map(x=>`<tr><td>${x.i}</td><td>${x.branch||''}</td><td>${x.round??''}</td><td>${x.score??'–'}</td>`+
  `<td class="${x.pass?'ok':'bad'}">${x.pass?'✓ pass':'✗ fail'}</td><td>${x.wall_s??''}</td><td>${x.reuse??''}</td><td>${x.seen?fmtT(x.seen):''}</td></tr>`).join('');
 $(k+'_logp').textContent=r.log?`stdout: ${r.log}`:'stdout is not a file; asks come from transcript.jsonl only.';
 $(k+'_ev').textContent=r.events.length?r.events.join('\n'):'(none)'}

let last=null;const keys={};let nk=0;
function draw(d){if(!d)return;last=d;
 $('sub').textContent=`${d.n_alive} live run${d.n_alive===1?'':'s'} · finds persist.py processes every 2 s · monitoring since ${fmtT(d.monitor_started)} · updated ${fmtT(d.now)}`;
 drawGpus(d);drawQueue(d);drawJobs(d);
 const live=d.runs.filter(r=>r.alive!==false),past=d.runs.filter(r=>r.alive===false);
 const want=new Set(d.runs.map(r=>r.key));
 for(const [rk,k] of Object.entries(keys))if(!want.has(rk)){$('run_'+k)?.remove();delete keys[rk]}
 for(const r of d.runs){const k=keys[r.key]||(keys[r.key]='r'+(nk++));let s=$('run_'+k);
  const parent=r.alive===false?$('past'):$('runs');if(!s)s=skeleton(k);
  if(s.parentNode!==parent)parent.appendChild(s);
  if(r.alive===false&&!$('pastwrap').open)continue;updRun(k,r,d.now)}
 let none=$('runs').querySelector('.none');
 if(!live.length&&!none){none=document.createElement('div');none.className='none';
  none.textContent='No persist.py process running. Start one and it appears here within 2 s.';$('runs').prepend(none)}
 if(live.length&&none)none.remove();
 $('pastwrap').style.display=past.length?'':'none';$('pastsum').textContent=`Finished runs (${past.length})`}
$('pastwrap').addEventListener('toggle',()=>draw(last));
async function tick(){try{const r=await fetch('api');draw(await r.json())}catch(e){$('sub').textContent='monitor unreachable: '+e}}
tick();setInterval(tick,5000);addEventListener('resize',()=>draw(last));
</script></body></html>"""


def main():
    global QUEUE_FILE
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--goal", action="append", default=[],
                    help="also show this goal dir when no persist process runs it (repeatable)")
    ap.add_argument("--engine", action="append", default=[],
                    help="also sample this engine even with no run on it (repeatable)")
    ap.add_argument("--port", type=int, default=8791)
    ap.add_argument("--host", default="127.0.0.1", help="bind address (0.0.0.0 to view over the network)")
    ap.add_argument("--every", type=float, default=2.0, help="sample period, seconds")
    ap.add_argument("--state-dir", default="~/.cache/loop-monitor",
                    help="samples.jsonl + runs.json live here")
    ap.add_argument("--queue-file", default=str(QUEUE_FILE),
                    help="workq status.json to display (scripts/workq.py)")
    a = ap.parse_args()
    QUEUE_FILE = pathlib.Path(a.queue_file)
    state_dir = pathlib.Path(a.state_dir).expanduser()
    state_dir.mkdir(parents=True, exist_ok=True)
    load_state(state_dir)
    S["pinned"] = [os.path.normpath(str(pathlib.Path(g).resolve().parent if g.endswith(".json")
                                        else pathlib.Path(g).resolve())) for g in a.goal]
    threading.Thread(target=sampler, args=([e.rstrip("/") for e in a.engine], a.every, state_dir),
                     daemon=True).start()

    class H(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path.rstrip("/") in ("", "/index.html"):
                body, ctype = PAGE.encode("utf-8"), "text/html; charset=utf-8"
            elif self.path.startswith("/api"):
                body, ctype = json.dumps(snapshot()).encode("utf-8"), "application/json"
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    print(f"loop monitor: http://{a.host}:{a.port}/  state={state_dir}")
    ThreadingHTTPServer((a.host, a.port), H).serve_forever()


if __name__ == "__main__":
    main()
