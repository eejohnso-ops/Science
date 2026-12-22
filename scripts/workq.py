#!/usr/bin/env python3
"""Sequential work queue: run scriptable items one after another, recorded.

The sequenced plan (error anatomy -> loop-kit hygiene -> ruler feasibility
probes -> CMP probe) becomes infrastructure: definitions live in
results/queue/queue.json; the runner executes items strictly in order, one
at a time, nice'd, each log in results/queue/logs/<id>.log, and keeps
results/queue/status.json atomically updated (state, pid, start/end, exit,
last log line) so the loop monitor can render live status and anything else
(curl) can ask where the chain stands.

Design rules learned from this program:
  - single concurrent worker (scored runs are grade-bound on this host);
  - everything nice'd by default (CPU courtesy to live runs);
  - a daemon restart RE-ADOPTS an item whose pid died (marked interrupted,
    never silently re-run) - append-only honesty applied to compute;
  - touch results/queue/STOP to finish the daemon after the current item.

Usage:
  python3 scripts/workq.py --run        # the daemon (start with nohup)
  python3 scripts/workq.py --list       # print the chain and states
  python3 scripts/workq.py --add ID TITLE CMD   # append a new item
"""
import argparse
import json
import os
import pathlib
import subprocess
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
QDIR = ROOT / "results" / "queue"
QF = QDIR / "queue.json"
SF = QDIR / "status.json"
LOGS = QDIR / "logs"
POLL_S = 5


def utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def tail(path, n=200):
    try:
        with open(path, "rb") as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - 4096))
            lines = [l.strip() for l in f.read().decode("utf-8", "replace").splitlines()]
        return next((l for l in reversed(lines) if l), "")[:n]
    except OSError:
        return ""


def load_defs():
    try:
        return json.loads(QF.read_text())
    except (OSError, ValueError):
        return []


def load_status():
    try:
        return json.loads(SF.read_text())
    except (OSError, ValueError):
        return {}


def save_status(st):
    tmp = SF.with_suffix(".tmp")
    tmp.write_text(json.dumps(st, indent=1))
    tmp.replace(SF)


def merge_status(defs):
    """State file follows the queue file: same id keeps its state; new ids
    join as queued; removed ids stay gone."""
    prev = load_status().get("items", {})
    items = {}
    for d in defs:
        it = prev.get(d["id"]) or {}
        it.update({"id": d["id"], "title": d.get("title", d["id"]),
                   "cmd": d.get("cmd"), "state": it.get("state", "queued"),
                   "log": str(LOGS / f"{d['id']}.log")})
        items[d["id"]] = it
    return items


def run_daemon():
    LOGS.mkdir(parents=True, exist_ok=True)
    order = [d["id"] for d in load_defs()]
    items = merge_status(load_defs())
    save_status({"daemon_pid": os.getpid(), "updated": utc(), "items": items})
    print(f"workq daemon pid {os.getpid()}: {len(order)} items")
    while True:
        items = merge_status(load_defs())
        order = [d["id"] for d in load_defs()]
        if (QDIR / "STOP").exists():
            save_status({"daemon_pid": None, "updated": utc(), "items": items,
                         "note": "STOP file present - daemon exited"})
            print("STOP file: daemon exiting")
            return
        running = next((items[i] for i in order if items[i]["state"] == "running"), None)
        if running:                       # re-adopt after a daemon crash
            if running.get("pid") and os.path.exists(f"/proc/{running['pid']}"):
                try:  # zombie from a previous daemon generation: reap so it can be judged
                    cpid, status = os.waitpid(running["pid"], os.WNOHANG)
                except ChildProcessError:
                    cpid = 0
                if cpid and os.WIFEXITED(status):
                    code = os.WEXITSTATUS(status)
                    running.update(state="done" if code == 0 else "failed", exit=code,
                                   ended=utc(), last_line=tail(running["log"]))
                    print(f"{running['id']}: reaped from previous daemon - {running['state']} (exit {code})")
                    running = None       # settled; let `if not running` advance the chain
                # else: genuinely alive, keep the running state
            else:
                running.update(state="interrupted", exit=None, ended=utc())
                print(f"{running['id']}: was running but pid is gone - marked interrupted")
            save_status({"daemon_pid": os.getpid(), "updated": utc(), "items": items})
        if not running:
            nxt = next((items[i] for i in order if items[i]["state"] == "queued"), None)
            if nxt:
                log = open(nxt["log"], "a")
                log.write(f"\n=== {nxt['id']} started {utc()} :: {nxt['cmd']}\n")
                log.flush()
                p = subprocess.Popen(["bash", "-c", "nice -n 19 " + nxt["cmd"]],
                                     cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                     start_new_session=True)
                nxt.update(state="running", pid=p.pid, started=utc(), ended=None,
                           exit=None, log_handle_open=True)
                running = nxt
                print(f"started {nxt['id']} pid {p.pid}")
            else:
                done = all(items[i]["state"] in ("done", "failed", "interrupted", "skipped")
                           for i in order)
                save_status({"daemon_pid": os.getpid(), "updated": utc(), "items": items,
                             "note": "chain complete" if done else "idle"})
                if done:
                    idle_rounds = getattr(run_daemon, "_idle", 0) + 1
                    run_daemon._idle = idle_rounds
                    if idle_rounds >= 36:      # ~3 min grace for late enqueues
                        return
                else:
                    run_daemon._idle = 0
        if running:                       # poll the live item
            pid = running["pid"]
            state = None
            try:
                for line in open(f"/proc/{pid}/status"):
                    if line.startswith("State:"):
                        state = line.split()[1]
                        break
            except OSError:
                pass
            alive = state is not None and state != "Z"   # zombie = dead but unreaped
            if alive:
                running["last_line"] = tail(running["log"])
                running["updated"] = utc()
                save_status({"daemon_pid": os.getpid(), "updated": utc(), "items": items})
            else:
                code = None
                try:
                    cpid, status = os.waitpid(pid, os.WNOHANG)
                    if cpid and os.WIFEXITED(status):
                        code = os.WEXITSTATUS(status)
                except ChildProcessError:
                    pass                # not our child (daemon restarted): unknown code
                running.update(state="done" if code == 0 else "failed",
                               exit=code, ended=utc(), last_line=tail(running["log"]))
                print(f"{running['id']}: {running['state']} (exit {code})")
                save_status({"daemon_pid": os.getpid(), "updated": utc(), "items": items})
        time.sleep(POLL_S)


def show():
    st = load_status()
    items = st.get("items", {})
    order = [d["id"] for d in load_defs()]
    print(f"daemon pid: {st.get('daemon_pid')}   updated {st.get('updated')}   {st.get('note') or ''}")
    for i in order:
        it = items.get(i, {})
        line = f"[{it.get('state','?'):>11}] {i:<24} {it.get('title','')}"
        if it.get("state") == "running":
            line += f"   pid {it.get('pid')} since {it.get('started')}  … {it.get('last_line','')}"
        elif it.get("exit") is not None:
            line += f"   exit {it.get('exit')}"
        print(line)


def add(item_id, title, cmd):
    defs = load_defs()
    if any(d["id"] == item_id for d in defs):
        sys.exit(f"{item_id} already in queue")
    defs.append({"id": item_id, "title": title, "cmd": cmd})
    tmp = QF.with_suffix(".tmp")
    tmp.write_text(json.dumps(defs, indent=1))
    tmp.replace(QF)
    print(f"enqueued {item_id}")


import sys  # noqa: E402  (add() uses it)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--run", action="store_true", help="run the queue daemon")
    g.add_argument("--list", action="store_true", help="print chain + states")
    g.add_argument("--add", nargs=3, metavar=("ID", "TITLE", "CMD"),
                   help="append an item to the queue")
    a = ap.parse_args()
    QDIR.mkdir(parents=True, exist_ok=True)
    if a.run:
        run_daemon()
    elif a.list:
        show()
    else:
        add(*a.add)


if __name__ == "__main__":
    main()
