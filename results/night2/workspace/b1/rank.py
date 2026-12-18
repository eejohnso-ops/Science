import math
import statistics as st


def _mad(xs):
    if not xs:
        return 0.0
    m = st.median(xs)
    return st.median([abs(x - m) for x in xs]) or 1e-9


def _prep(c):
    t, m, e = c
    n = len(t)
    med = st.median(m)
    resid = [x - med for x in m]
    madm = _mad(resid)
    mederr = st.median(e) if e else 0.05
    # robust scale of natural scatter (errs are optimistic -> use MAD floor)
    sig = max(1.4826 * madm, mederr)
    z = [r / sig for r in resid]
    span = t[-1] - t[0] if n >= 2 else 0.0
    dts = [t[i + 1] - t[i] for i in range(n - 1)] if n >= 2 else []
    med_dt = (st.median(dts) if dts else 0.0) or 1e-6
    return dict(t=t, m=m, e=e, n=n, resid=resid, z=z, sig=sig,
                span=span, med_dt=med_dt, madm=madm, mederr=mederr)


def _step_score(p):
    t, z = p["t"], p["z"]
    n = len(z)
    if n < 6:
        return 0.0
    pre = [0.0] * (n + 1)
    for i in range(n):
        pre[i + 1] = pre[i] + z[i]
    best = 0.0
    for k in range(3, n - 2):
        d = abs((pre[n] - pre[k]) / (n - k) - pre[k] / k) * math.sqrt(k * (n - k) / n)
        if d > best:
            best = d
    return best


def _run_score(p):
    z = p["z"]
    th, bp, bn, cp, cn = 1.0, 0, 0, 0, 0
    for v in z:
        if v > th:
            cp += 1; cn = 0
        elif v < -th:
            cn += 1; cp = 0
        else:
            cp = cn = 0
        bp = max(bp, cp); bn = max(bn, cn)
    return (bp + bn) / 2.0


def _transit_score(p):
    t, z = p["t"], p["z"]
    n = len(z)
    if n < 4:
        return 0.0
    w = max(3, min(n, int(2.5 / p["med_dt"]) + 1))
    best = 0.0
    for i in range(0, n - w + 1):
        seg = z[i:i + w]
        pos = sum(v for v in seg if v > 0)
        neg = sum(-v for v in seg if v < 0)
        best = max(best, (pos + neg) / math.sqrt(w))
    return best


def _fold(p, P):
    t, z = p["t"], p["z"]
    n = len(z)
    lo = [z[i] for i in range(n) if ((t[i] % P) / P) < 0.5]
    hi = [z[i] for i in range(n) if ((t[i] % P) / P) >= 0.5]
    if len(lo) < 3 or len(hi) < 3:
        return 0.0
    d = abs(st.median(hi) - st.median(lo))
    return d * min(len(lo), len(hi)) / n


def _eclipse_score(p):
    span = p["span"]
    if span < 3.0:
        return 0.0
    best, P = 0.0, 2.0
    while P <= 12.0 and P <= span:
        s = _fold(p, P)
        if s > best:
            best = s
        P *= 1.12
    return best


def _features(p):
    z = p["z"]
    n = p["n"]
    # GLOBAL excess of deviation-from-median vs the clean pool's own scale.
    # This is the dominant discriminator: planted curves carry extra excursion
    # beyond natural variability; spiky-but-clean stars don't exceed it on average.
    mean_abs = st.mean([abs(v) for v in z]) if z else 0.0
    rms = math.sqrt(st.mean([v * v for v in z])) if z else 0.0
    mx = max((abs(v) for v in z), default=0.0)
    # structure bonuses (mild, so localized spikes alone don't dominate)
    run = _run_score(p)
    transit = _transit_score(p)
    eclipse = _eclipse_score(p)
    step = _step_score(p)
    return dict(mean_abs=mean_abs, rms=rms, maxz=mx, run=run,
                transit=transit, eclipse=eclipse, step=step, n=n)


def rank(train_curves, test_curves):
    tp = [_prep(c) for c in train_curves]
    tf = [_features(p) for p in tp]

    # calibrate every statistic against the CLEAN pool distribution
    stats = {}
    for k in ("mean_abs", "rms", "maxz", "run", "transit", "eclipse", "step"):
        c = [f[k] for f in tf]
        med = st.median(c)
        sd = 1.4826 * _mad(c) or 1e-9
        stats[k] = (med, sd)

    def zof(k, v):
        m, s = stats[k]
        return (v - m) / s

    scores = []
    for idx, c in enumerate(test_curves):
        p = _prep(c)
        f = _features(p)
        # global excess dominates; structure gives a gentle tie-breaker
        base = zof("mean_abs", f["mean_abs"]) + 0.35 * zof("rms", f["rms"])
        struct = (0.12 * zof("run", f["run"]) +
                  0.12 * zof("transit", f["transit"]) +
                  0.12 * zof("eclipse", f["eclipse"]) +
                  0.12 * zof("step", f["step"]))
        tail = 0.25 * zof("maxz", f["maxz"])
        total = base + struct + tail
        scores.append((total, idx))

    scores.sort(key=lambda x: (-x[0], x[1]))
    return [idx for _, idx in scores]
