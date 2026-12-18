import math
import statistics as st
from collections import defaultdict


def _mad(xs):
    if not xs:
        return 0.0
    m = st.median(xs)
    return st.median([abs(x - m) for x in xs])


def _prep(curve):
    t, m, e = curve
    n = len(t)
    base = st.median(m)
    resid = [mi - base for mi in m]
    madr = _mad(resid) or 1e-9
    # robust per-curve scale of the natural scatter (errs are optimistic)
    sigma = max(madr * 1.4826, st.median(e))
    # robustly normalized residual
    zres = [r / sigma for r in resid]

    mederr = st.median(e) if e else 0.05
    span = t[-1] - t[0] if n >= 2 else 0.0
    mean_dt = (span / (n - 1)) if n >= 2 else 0.0

    # max deviation in err units (naive stat, for reference features)
    maxdev_err = max((abs(r) / (ei if ei > 1e-9 else mederr) for r, ei in zip(resid, e)), default=0.0)

    return {
        "t": t, "m": m, "e": e, "n": n, "resid": resid, "zres": zres,
        "sigma": sigma, "mederr": mederr, "span": span, "mean_dt": mean_dt,
        "mad": madr, "maxdev_err": maxdev_err, "base": base,
    }


def _max_abs_z(z):
    return max((abs(v) for v in z), default=0.0)


def _longest_run_sign(z):
    # longest contiguous run of same-sign large residuals (step/transit/flare body)
    best = 0
    cur_pos = cur_neg = 0
    th = 1.0
    for v in z:
        if v > th:
            cur_pos += 1; cur_neg = 0
        elif v < -th:
            cur_neg += 1; cur_pos = 0
        else:
            cur_pos = cur_neg = 0
        best = max(best, cur_pos, cur_neg)
    return best


def _skew(z):
    n = len(z)
    if n < 3:
        return 0.0
    mu = st.mean(z)
    sd = st.pstdev(z) or 1e-9
    s = sum(((v - mu) / sd) ** 3 for v in z)
    return s / n


def _kurt(z):
    n = len(z)
    if n < 4:
        return 0.0
    mu = st.mean(z)
    sd = st.pstdev(z) or 1e-9
    s = sum(((v - mu) / sd) ** 4 for v in z)
    return s / n - 3.0


def _step_score(p):
    """Best two-segment mean difference (normalized), for step/outburst."""
    t, z = p["t"], p["zres"]
    n = len(t)
    if n < 6:
        return 0.0
    # prefix sums of zres
    pre = [0.0] * (n + 1)
    for i in range(n):
        pre[i + 1] = pre[i] + z[i]
    best = 0.0
    minfrac = 2
    for k in range(minfrac, n - minfrac + 1):
        m1 = pre[k] / k
        m2 = (pre[n] - pre[k]) / (n - k)
        d = abs(m2 - m1) * math.sqrt(k * (n - k) / n)
        if d > best:
            best = d
    return best


def _outlier_count(z, th=3.0):
    return sum(1 for v in z if abs(v) > th)


def _fold_period(p, period):
    """Fold residuals on a period; return (depth_ratio, n_inliers)."""
    t, z = p["t"], p["zres"]
    n = len(t)
    if n < 8 or period <= 0:
        return 0.0
    # bin into two phases using median split
    phase = [((ti % period) / period) for ti in t]
    lo = [z[i] for i in range(n) if phase[i] < 0.5]
    hi = [z[i] for i in range(n) if phase[i] >= 0.5]
    if len(lo) < 3 or len(hi) < 3:
        return 0.0
    d = abs(st.median(hi) - st.median(lo))
    # require the dimming (positive mag = fainter) to be in one phase consistently
    return d * min(len(lo), len(hi)) / n


def _eclipse_score(p):
    """Search periods 2-12 days for repeated box dimmings."""
    t, z = p["t"], p["zres"]
    span = p["span"]
    if span < 3.0:
        return 0.0
    best = 0.0
    # coarse period grid
    P = 2.0
    while P <= 12.0 and P <= span:
        s = _fold_period(p, P)
        if s > best:
            best = s
        P *= 1.15
    return best


def _flare_score(p):
    """Asymmetric fast-rise slow-decay: look for a sharp positive spike then tail."""
    t, z = p["t"], p["zres"]
    n = len(t)
    if n < 6:
        return 0.0
    best = 0.0
    # sliding window mean of positive residuals; flares give a localized high bump
    w = max(3, int(n * 0.12))
    for i in range(0, n - w + 1):
        seg = z[i:i + w]
        pos = sum(v for v in seg if v > 0)
        score = pos / math.sqrt(w)
        if score > best:
            best = score
    return best


def _transit_score(p):
    """Box dimming (positive mag excursion) shorter than ~2 days, few points."""
    t, z = p["t"], p["zres"]
    n = len(t)
    if n < 4:
        return 0.0
    # a single localized cluster of same-sign residuals (dimming => positive resid)
    best = 0.0
    for w in (3, 5, 7):
        for i in range(0, n - w + 1):
            seg = z[i:i + w]
            mean_pos = sum(v for v in seg if v > 0) / w
            # require the window be narrow in time and mostly positive
            dt = t[i + w - 1] - t[i]
            if dt <= 2.5:
                sc = mean_pos * math.sqrt(w)
                if sc > best:
                    best = sc
    return best


def _features(p):
    z = p["zres"]
    f = {}
    f["maxz"] = _max_abs_z(z)
    f["out3"] = _outlier_count(z, 3.0)
    f["out4"] = _outlier_count(z, 4.0)
    f["run"] = _longest_run_sign(z)
    f["skew"] = abs(_skew(z))
    f["kurt"] = _kurt(z)
    f["step"] = _step_score(p)
    f["flare"] = _flare_score(p)
    f["transit"] = _transit_score(p)
    f["eclipse"] = _eclipse_score(p)
    f["n"] = p["n"]
    f["span"] = p["span"]
    return f


def rank(train_curves, test_curves):
    # Build a calibration baseline from train curves (what natural variability looks like).
    tp = [_prep(c) for c in train_curves]
    tf = [_features(p) for p in tp]

    def col(name):
        return [f[name] for f in tf]

    # Robust baseline: median and MAD of each feature across clean curves.
    stats = {}
    for k in ("maxz", "out3", "out4", "run", "skew", "kurt",
              "step", "flare", "transit", "eclipse"):
        c = col(k)
        med = st.median(c)
        madr = _mad(c) or 1e-9
        stats[k] = (med, madr * 1.4826)

    # For count features also cap influence of very long curves by normalizing per point.
    ncol = col("n")
    med_n = st.median(ncol) if ncol else 100.0

    def zscore(name, val, n):
        med, sd = stats[name]
        # normalize counts by sqrt(n) to compare across curve lengths
        if name in ("out3", "out4", "run"):
            base_n = math.sqrt(max(n, 1)) / math.sqrt(med_n)
            v = val / max(base_n, 1e-9)
            m2 = med / max(math.sqrt(med_n), 1e-9)
        else:
            v = val
            m2 = med
        return (v - m2) / sd

    scores = []
    for idx, c in enumerate(test_curves):
        p = _prep(c)
        f = _features(p)
        n = f["n"]
        # Combine shape detectors: a curve is anomalous if it stands out on ANY shape statistic.
        s_step = zscore("step", f["step"], n)
        s_flare = zscore("flare", f["flare"], n)
        s_transit = zscore("transit", f["transit"], n)
        s_ecl = zscore("eclipse", f["eclipse"], n)
        s_maxz = zscore("maxz", f["maxz"], n)
        s_out3 = zscore("out3", f["out3"], n)
        s_run = zscore("run", f["run"], n)

        shape = max(s_step, s_flare, s_transit, s_ecl)
        pointwise = max(s_maxz, s_out3 * 0.7, s_run * 0.5)
        # final score: emphasize shapes but keep a floor of raw outlier evidence
        total = shape + 0.4 * pointwise

        scores.append((total, idx))

    scores.sort(key=lambda x: (-x[0], x[1]))
    return [idx for _, idx in scores]
