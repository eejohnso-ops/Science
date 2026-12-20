#!/usr/bin/env python3
"""Live monitor for a loop-kit persist run: is the GPU kept busy with useful work?

Stdlib only. A background sampler polls the engine's /metrics (live.state,
per-request records, hardware) every --every seconds and nvidia-smi every 5 s,
appends compact samples to a JSONL log (so a restart keeps history), and
re-reads the goal's transcript.jsonl for per-ask scores. One page, refreshing
every 5 s, shows:

  - engine busy fraction (not idle) over the last 15 min and since monitoring began
  - engine busy % per minute, GPU utilization per GPU
  - per-ask score with best-so-far, and the ask table

Usage:
  python3 scripts/loop_monitor.py --goal goals/<name> [--engine http://100.78.20.80:8105]
      [--port 8791] [--host 127.0.0.1] [--log ~/.cache/loop-monitor/<name>.jsonl]

Read-only: it never writes into the goal directory and never sends a request
to the engine other than GET /metrics.
"""
import argparse
import json
import pathlib
import subprocess
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

LOCK = threading.Lock()
S = {"samples": [], "gpus": [], "requests": {}, "row_seen": {}, "live": None,
     "engine_err": None, "started": time.time()}
KEEP_S = 48 * 3600


def http_json(url, timeout=3):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def nvidia():
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,name,utilization.gpu,power.draw,memory.used",
             "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5).stdout
    except (OSError, subprocess.TimeoutExpired):
        return []
    gpus = []
    for line in out.strip().splitlines():
        p = [x.strip() for x in line.split(",")]
        if len(p) == 5:
            try:
                gpus.append({"i": int(p[0]), "name": p[1], "util": float(p[2]),
                             "power": float(p[3]) if p[3] not in ("[N/A]", "N/A") else None})
            except ValueError:
                pass
    return gpus


def sampler(engine, every, log):
    last_nv = 0.0
    while True:
        t = time.time()
        rec = {"t": round(t, 1)}
        try:
            m = http_json(engine.rstrip("/") + "/metrics")
            live = m.get("live") or {}
            rec["state"] = live.get("state")
            rec["tok_s"] = live.get("tok_s")
            reqs = m.get("requests") or []
            with LOCK:
                S["live"] = live
                S["engine_err"] = None
                for r in reqs:
                    rid = r.get("id")
                    if rid and rid not in S["requests"]:
                        S["requests"][rid] = {k: r.get(k) for k in (
                            "id", "time", "duration_s", "prompt_tokens", "reused",
                            "output_tokens", "decode_tok_s", "finish")}
                        rec.setdefault("req", []).append(S["requests"][rid])
        except Exception as e:  # engine down or restarting: record the gap
            rec["state"] = "unreachable"
            with LOCK:
                S["engine_err"] = str(e)[:200]
        if t - last_nv >= 5:
            last_nv = t
            g = nvidia()
            if g:
                rec["gpu"] = [[x["i"], x["util"], x["power"]] for x in g]
                with LOCK:
                    S["gpus"] = g
        with LOCK:
            S["samples"].append(rec)
            cut = t - KEEP_S
            while S["samples"] and S["samples"][0]["t"] < cut:
                S["samples"].pop(0)
        try:
            with log.open("a") as f:
                f.write(json.dumps(rec, separators=(",", ":")) + "\n")
        except OSError:
            pass
        time.sleep(max(0.2, every - (time.time() - t)))


def load_log(log):
    if not log.exists():
        return
    cut = time.time() - KEEP_S
    for line in log.read_text().splitlines():
        try:
            rec = json.loads(line)
        except ValueError:
            continue
        if rec.get("t", 0) < cut:
            continue
        S["samples"].append(rec)
        for r in rec.get("req", []):
            S["requests"][r["id"]] = r
    if S["samples"]:
        S["started"] = S["samples"][0]["t"]


def busy_frac(samples, since):
    xs = [s for s in samples if s["t"] >= since and s.get("state") != "unreachable"]
    if not xs:
        return None
    return sum(1 for s in xs if s.get("state") not in (None, "idle")) / len(xs)


def snapshot(goal_dir):
    now = time.time()
    goal = {}
    gj = goal_dir / "goal.json"
    if gj.exists():
        try:
            goal = json.loads(gj.read_text())
        except ValueError:
            pass
    rows, tr_mtime = [], None
    tr = goal_dir / "transcript.jsonl"
    if tr.exists():
        tr_mtime = tr.stat().st_mtime
        try:
            rows = json.loads(tr.read_text()).get("iterations") or []
        except ValueError:
            rows = []
    best = None
    bm = goal_dir / "best" / "meta.json"
    if bm.exists():
        try:
            best = json.loads(bm.read_text())
        except ValueError:
            pass
    with LOCK:
        for r in rows:  # first time this monitor saw each ask (round granularity)
            S["row_seen"].setdefault(r.get("i"), round(tr_mtime or now))
        samples = list(S["samples"])
        reqs = sorted(S["requests"].values(), key=lambda r: r.get("time") or 0)
        live, err, gpus, started = S["live"], S["engine_err"], S["gpus"], S["started"]
        seen = dict(S["row_seen"])
    # per-minute buckets over the last 6 h
    t0 = max(started, now - 6 * 3600)
    buckets = {}
    for s in samples:
        if s["t"] < t0:
            continue
        b = int(s["t"] // 60) * 60
        d = buckets.setdefault(b, {"n": 0, "busy": 0, "down": 0, "gpu": {}})
        if s.get("state") == "unreachable":
            d["down"] += 1
        else:
            d["n"] += 1
            d["busy"] += s.get("state") not in (None, "idle")
        for i, u, _p in s.get("gpu", []):
            d["gpu"].setdefault(i, []).append(u)
    minutes = [{"t": b,
                "busy": (d["busy"] / d["n"]) if d["n"] else None,
                "gpu": {i: sum(v) / len(v) for i, v in d["gpu"].items()}}
               for b, d in sorted(buckets.items())]
    recent = [r for r in reqs if (r.get("time") or 0) >= now - 900 and r.get("decode_tok_s")]
    budget = goal.get("budget", {})
    return {
        "now": now, "goal": goal_dir.name, "objective": goal.get("objective"),
        "model": goal.get("model"), "budget_iters": budget.get("iterations"),
        "budget_wall_s": budget.get("wall_s"), "transcript_mtime": tr_mtime,
        "monitor_started": started,
        "rows": [{"i": r.get("i"), "branch": r.get("branch"), "round": r.get("round"),
                  "score": r.get("score"), "pass": r.get("pass"), "wall_s": r.get("wall_s"),
                  "reuse": r.get("reuse"), "seen": seen.get(r.get("i"))} for r in rows],
        "best": best, "live": live, "engine_err": err, "gpus": gpus,
        "busy_15m": busy_frac(samples, now - 900), "busy_all": busy_frac(samples, 0),
        "tok_s_15m": (sum(r["decode_tok_s"] for r in recent) / len(recent)) if recent else None,
        "minutes": minutes,
        "gpu_names": {g["i"]: g["name"] for g in gpus},
    }


PAGE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>loop monitor</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
.viz-root{color-scheme:light;--surface-0:#f6f6f4;--surface-1:#ffffff;--text-primary:#191919;
 --text-secondary:#666666;--grid:#e6e6e6;--axis:#bdbdbd;--series-1:#257de0;--series-2:#f47230;
 --good:#0a7d1f;--critical:#c62828}
@media (prefers-color-scheme:dark){:root:where(:not([data-theme="light"])) .viz-root{color-scheme:dark;
 --surface-0:#111111;--surface-1:#191919;--text-primary:#efefef;--text-secondary:#9c9c9c;--grid:#2b2b2b;
 --axis:#4a4a4a;--series-1:#338ced;--series-2:#e76624;--good:#3fbf55;--critical:#ef6b6b}}
:root[data-theme="dark"] .viz-root{color-scheme:dark;--surface-0:#111111;--surface-1:#191919;
 --text-primary:#efefef;--text-secondary:#9c9c9c;--grid:#2b2b2b;--axis:#4a4a4a;--series-1:#338ced;
 --series-2:#e76624;--good:#3fbf55;--critical:#ef6b6b}
body{margin:0}
.viz-root{background:var(--surface-0);color:var(--text-primary);font:14px/1.4 system-ui,sans-serif;
 min-height:100vh;padding:20px 24px;box-sizing:border-box}
h1{font-size:18px;margin:0 0 2px}.sub{color:var(--text-secondary);font-size:13px;margin-bottom:16px}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px;margin-bottom:16px}
.tile,.card{background:var(--surface-1);border-radius:10px;padding:14px 16px}
.tile .k{color:var(--text-secondary);font-size:12px}.tile .v{font-size:26px;font-weight:600;margin-top:2px}
.tile .n{color:var(--text-secondary);font-size:12px;margin-top:2px}
.grid2{display:grid;grid-template-columns:repeat(auto-fit,minmax(460px,1fr));gap:12px;margin-bottom:12px}
.card h2{font-size:14px;margin:0 0 2px}.card .d{color:var(--text-secondary);font-size:12px;margin-bottom:6px}
svg{display:block;width:100%;height:220px;overflow:visible}
svg text{fill:var(--text-secondary);font-size:11px}
.legend{display:flex;gap:14px;font-size:12px;color:var(--text-secondary);margin-top:4px}
.sw{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:5px;vertical-align:-1px}
.tip{position:fixed;pointer-events:none;background:var(--surface-1);color:var(--text-primary);
 border:1px solid var(--axis);border-radius:6px;padding:6px 8px;font-size:12px;display:none;z-index:9;
 box-shadow:0 2px 8px rgba(0,0,0,.15)}
table{border-collapse:collapse;width:100%;font-size:12px;font-variant-numeric:tabular-nums}
th,td{text-align:right;padding:3px 8px;border-bottom:1px solid var(--grid)}th{color:var(--text-secondary);font-weight:500}
td:first-child,th:first-child{text-align:left}.ok{color:var(--good)}.bad{color:var(--critical)}
.tablewrap{max-height:320px;overflow:auto}
button{background:var(--surface-1);color:var(--text-primary);border:1px solid var(--axis);border-radius:6px;
 padding:3px 10px;font:inherit;font-size:12px;cursor:pointer}
</style></head>
<body><div class="viz-root">
<div style="display:flex;justify-content:space-between;align-items:flex-start;gap:12px">
 <div><h1 id="title">loop monitor</h1><div class="sub" id="sub"></div></div>
 <button id="theme" aria-label="Toggle light/dark">Theme</button>
</div>
<div class="tiles" id="tiles"></div>
<div class="grid2">
 <div class="card"><h2>Engine busy, % of each minute</h2>
  <div class="d">Share of samples where the engine was not idle. Gaps mean the engine was unreachable.</div>
  <svg id="c_busy" role="img" aria-label="Engine busy percent per minute"></svg></div>
 <div class="card"><h2>GPU utilization, % (nvidia-smi, 1-min mean)</h2>
  <div class="d" id="gpu_d">Per GPU.</div>
  <svg id="c_gpu" role="img" aria-label="GPU utilization per minute"></svg><div class="legend" id="gpu_leg"></div></div>
</div>
<div class="grid2">
 <div class="card"><h2>Score per ask</h2>
  <div class="d">Verifier SCORE for each ask, with the best so far. 1.0 = pass.</div>
  <svg id="c_score" role="img" aria-label="Score per ask"></svg>
  <div class="legend"><span><span class="sw" style="background:var(--series-1)"></span>ask score</span>
   <span><span class="sw" style="background:var(--series-2)"></span>best so far</span></div></div>
 <div class="card"><h2>Asks</h2><div class="d">From transcript.jsonl (updated once per round). Seen = first time the monitor saw the row.</div>
  <div class="tablewrap"><table id="tbl"></table></div></div>
</div>
<div class="tip" id="tip"></div>
</div>
<script>
const $=id=>document.getElementById(id), NS="http://www.w3.org/2000/svg";
const css=v=>getComputedStyle(document.querySelector('.viz-root')).getPropertyValue(v).trim();
$('theme').onclick=()=>{const r=document.documentElement,d=r.dataset.theme||
 (matchMedia('(prefers-color-scheme: dark)').matches?'dark':'light');r.dataset.theme=d==='dark'?'light':'dark';draw(last)};
const fmtT=t=>new Date(t*1000).toLocaleTimeString([], {hour:'2-digit',minute:'2-digit'});
const pct=x=>x==null?'–':(100*x).toFixed(0)+'%';
const dur=s=>{if(s==null)return'–';s=Math.max(0,s);const h=Math.floor(s/3600),m=Math.floor(s%3600/60);return h?`${h}h ${m}m`:`${m}m`};
function el(tag,a,p){const e=document.createElementNS(NS,tag);for(const k in a)e.setAttribute(k,a[k]);if(p)p.appendChild(e);return e}
const tip=$('tip');
function showTip(ev,html){tip.innerHTML=html;tip.style.display='block';
 const x=Math.min(ev.clientX+12,innerWidth-tip.offsetWidth-8);tip.style.left=x+'px';tip.style.top=(ev.clientY+12)+'px'}
function hideTip(){tip.style.display='none'}

// generic frame: x numeric, y 0..ymax; returns scales
function frame(svg,xs,ymax,yfmt,xfmt){
 svg.innerHTML='';const W=svg.clientWidth||600,H=220,L=40,R=12,T=8,B=24;
 const x0=Math.min(...xs),x1=Math.max(...xs)+(xs.length<2?1:0);
 const X=v=>L+(W-L-R)*(x1===x0?0.5:(v-x0)/(x1-x0)),Y=v=>T+(H-T-B)*(1-v/ymax);
 for(let k=0;k<=4;k++){const v=ymax*k/4;el('line',{x1:L,x2:W-R,y1:Y(v),y2:Y(v),stroke:css('--grid'),'stroke-width':1},svg);
  const t=el('text',{x:L-6,y:Y(v)+4,'text-anchor':'end'},svg);t.textContent=yfmt(v)}
 const n=Math.min(6,xs.length);for(let k=0;k<n;k++){const v=x0+(x1-x0)*k/Math.max(1,n-1);
  const t=el('text',{x:X(v),y:H-6,'text-anchor':k===0?'start':k===n-1?'end':'middle'},svg);t.textContent=xfmt(v)}
 el('line',{x1:L,x2:W-R,y1:Y(0),y2:Y(0),stroke:css('--axis'),'stroke-width':1},svg);
 return {X,Y,W,H,L,R,T,B}
}
function empty(svg,msg){svg.innerHTML='';const t=el('text',{x:12,y:24},svg);t.textContent=msg}

function drawBusy(d){const svg=$('c_busy'),m=d.minutes;
 if(!m.length)return empty(svg,'No samples yet.');
 const f=frame(svg,m.map(r=>r.t),1,v=>(100*v).toFixed(0)+'%',fmtT);
 const bw=Math.max(1,(f.W-f.L-f.R)/Math.max(m.length,1)-2);
 for(const r of m){if(r.busy==null)continue;const x=f.X(r.t)-bw/2,y=f.Y(r.busy),h=f.Y(0)-y;
  el('rect',{x,y,width:bw,height:Math.max(0,h),rx:Math.min(2,bw/2),fill:css('--series-1')},svg)}
 hover(svg,f,m.map(r=>r.t),i=>`${fmtT(m[i].t)}<br>busy <b>${pct(m[i].busy)}</b>`)}

function drawGpu(d){const svg=$('c_gpu'),m=d.minutes.filter(r=>Object.keys(r.gpu).length);
 const ids=[...new Set(m.flatMap(r=>Object.keys(r.gpu)))].sort().slice(0,2);
 const cols=['--series-1','--series-2'];
 $('gpu_leg').innerHTML=ids.map((g,k)=>`<span><span class="sw" style="background:var(${cols[k]})"></span>GPU ${g} ${d.gpu_names[g]||''}</span>`).join('');
 if(!m.length)return empty(svg,'No nvidia-smi samples yet.');
 const f=frame(svg,m.map(r=>r.t),100,v=>v.toFixed(0)+'%',fmtT);
 ids.forEach((g,k)=>{const pts=m.filter(r=>r.gpu[g]!=null).map(r=>`${f.X(r.t)},${f.Y(r.gpu[g])}`);
  if(pts.length)el('polyline',{points:pts.join(' '),fill:'none',stroke:css(cols[k]),'stroke-width':2,'stroke-linejoin':'round'},svg)});
 hover(svg,f,m.map(r=>r.t),i=>`${fmtT(m[i].t)}`+ids.map(g=>`<br>GPU ${g}: <b>${m[i].gpu[g]==null?'–':m[i].gpu[g].toFixed(0)+'%'}</b>`).join(''))}

function drawScore(d){const svg=$('c_score'),rows=d.rows.filter(r=>r.score!=null);
 if(!rows.length)return empty(svg,'No asks yet.');
 const ymax=Math.max(1,...rows.map(r=>r.score));
 const f=frame(svg,rows.map(r=>r.i),ymax,v=>v.toFixed(2),v=>'ask '+Math.round(v));
 el('line',{x1:f.L,x2:f.W-f.R,y1:f.Y(1),y2:f.Y(1),stroke:css('--axis'),'stroke-dasharray':'4 3'},svg);
 const pl=el('text',{x:f.W-f.R,y:f.Y(1)-4,'text-anchor':'end'},svg);pl.textContent='pass';
 let b=-Infinity;const best=rows.map(r=>(b=Math.max(b,r.score)));
 el('polyline',{points:rows.map((r,k)=>`${f.X(r.i)},${f.Y(best[k])}`).join(' '),fill:'none',
  stroke:css('--series-2'),'stroke-width':2,'stroke-linejoin':'round'},svg);
 for(const r of rows)el('circle',{cx:f.X(r.i),cy:f.Y(r.score),r:4,fill:css('--series-1'),
  stroke:css('--surface-1'),'stroke-width':2},svg);
 hover(svg,f,rows.map(r=>r.i),k=>{const r=rows[k];return `ask ${r.i} · ${r.branch||''} round ${r.round??'–'}<br>score <b>${r.score}</b>${r.pass?' (pass)':''}<br>best so far ${best[k]}<br>wall ${r.wall_s}s`})}

function hover(svg,f,xs,html){const g=el('line',{y1:f.T,y2:f.H-f.B,stroke:css('--axis'),'stroke-width':1,visibility:'hidden'},svg);
 svg.onmousemove=ev=>{const r=svg.getBoundingClientRect(),px=ev.clientX-r.left;let k=0,bd=1e9;
  xs.forEach((v,i)=>{const dd=Math.abs(f.X(v)-px);if(dd<bd){bd=dd;k=i}});
  g.setAttribute('x1',f.X(xs[k]));g.setAttribute('x2',f.X(xs[k]));g.setAttribute('visibility','visible');showTip(ev,html(k))};
 svg.onmouseleave=()=>{g.setAttribute('visibility','hidden');hideTip()}}

function tiles(d){const live=d.live||{},rows=d.rows,best=d.best;
 const used=rows.length,bi=d.budget_iters,state=d.engine_err?'unreachable':(live.state||'–');
 const bestScore=rows.reduce((a,r)=>r.score!=null&&r.score>a?r.score:a,-Infinity);
 const passes=rows.filter(r=>r.pass).length,wall=rows.reduce((a,r)=>a+(r.wall_s||0),0);
 const T=[
  ['Engine busy, last 15 min',pct(d.busy_15m),`now: ${state}${live.phase?' · '+live.phase:''}`],
  ['Engine busy, whole monitor window',pct(d.busy_all),`since ${fmtT(d.monitor_started)} (${dur(d.now-d.monitor_started)})`],
  ['Asks used',bi?`${used} / ${bi}`:`${used}`,`ask time logged ${dur(wall)}`],
  ['Best score',isFinite(bestScore)?bestScore.toFixed(4):'–',`${passes} passing ask${passes===1?'':'s'}${best&&best.i?` · best file: ask ${best.i}`:''}`],
  ['Decode speed, last 15 min',d.tok_s_15m==null?'–':d.tok_s_15m.toFixed(0)+' tok/s','mean over completed requests'],
 ];
 $('tiles').innerHTML=T.map(([k,v,n])=>`<div class="tile"><div class="k">${k}</div><div class="v">${v}</div><div class="n">${n}</div></div>`).join('')}

function table(d){const rows=[...d.rows].reverse();
 $('tbl').innerHTML='<tr><th>ask</th><th>branch</th><th>round</th><th>score</th><th>result</th><th>wall s</th><th>reuse</th><th>seen</th></tr>'+
  rows.map(r=>`<tr><td>${r.i}</td><td>${r.branch||''}</td><td>${r.round??''}</td><td>${r.score??'–'}</td>`+
  `<td class="${r.pass?'ok':'bad'}">${r.pass?'✓ pass':'✗ fail'}</td><td>${r.wall_s??''}</td><td>${r.reuse??''}</td><td>${r.seen?fmtT(r.seen):''}</td></tr>`).join('')}

let last=null;
function draw(d){if(!d)return;last=d;
 $('title').textContent=`loop monitor · ${d.goal}`;
 $('sub').textContent=`${d.model||''}${d.objective?' · '+d.objective:''}${d.transcript_mtime?' · transcript updated '+fmtT(d.transcript_mtime):' · no transcript yet'}${d.engine_err?' · engine unreachable: '+d.engine_err:''}`;
 tiles(d);drawBusy(d);drawGpu(d);drawScore(d);table(d)}
async function tick(){try{const r=await fetch('api');draw(await r.json())}catch(e){$('sub').textContent='monitor unreachable: '+e}}
tick();setInterval(tick,5000);addEventListener('resize',()=>draw(last));
</script></body></html>"""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--goal", required=True, help="goal directory (holds goal.json, transcript.jsonl)")
    ap.add_argument("--engine", default="http://100.78.20.80:8105")
    ap.add_argument("--port", type=int, default=8791)
    ap.add_argument("--host", default="127.0.0.1", help="bind address (0.0.0.0 to view over the network)")
    ap.add_argument("--every", type=float, default=2.0, help="engine sample period, seconds")
    ap.add_argument("--log", help="sample log (JSONL); default ~/.cache/loop-monitor/<goal>.jsonl")
    a = ap.parse_args()
    goal_dir = pathlib.Path(a.goal).resolve()
    log = pathlib.Path(a.log).expanduser() if a.log else \
        pathlib.Path.home() / ".cache" / "loop-monitor" / f"{goal_dir.name}.jsonl"
    log.parent.mkdir(parents=True, exist_ok=True)
    load_log(log)
    threading.Thread(target=sampler, args=(a.engine, a.every, log), daemon=True).start()

    class H(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path.rstrip("/") in ("", "/index.html"):
                body, ctype = PAGE.encode("utf-8"), "text/html; charset=utf-8"
            elif self.path.startswith("/api"):
                body, ctype = json.dumps(snapshot(goal_dir)).encode("utf-8"), "application/json"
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

    print(f"loop monitor: http://{a.host}:{a.port}/  goal={goal_dir}  engine={a.engine}  log={log}")
    ThreadingHTTPServer((a.host, a.port), H).serve_forever()


if __name__ == "__main__":
    main()
