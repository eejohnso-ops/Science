import math
import statistics
from collections import defaultdict

# ---------- feature extraction helpers ----------

def _mad(xs):
    n = len(xs)
    if n == 0:
        return 0.0
    m = statistics.median(xs)
    devs = sorted(abs(x - m) for x in xs)
    mid = devs[n // 2]
    if n % 2 == 0 and n > 1:
        mid = (devs[n // 2 - 1] + devs[n // 2]) / 2.0
    return mid

def _median(xs):
    return statistics.median(xs)

def _detrend(mags, times, deg=2):
    """Fit polynomial (deg<=2) of mag vs time; return residuals and rms."""
    n = len(mags)
    if n < 3:
        return [m - statistics.median(mags) for m in mags], 0.0
    # center times
    tmean = sum(times) / n
    ts = [t - tmean for t in times]
    if deg == 1:
        sx = sum(ts); sy = sum(mags)
        sxx = sum(x*x for x in ts); sxy = sum(x*y for x, y in zip(ts, mags))
        denom = n*sxx - sx*sx
        if abs(denom) < 1e-9:
            b = 0.0; a = sy / n
        else:
            b = (n*sxy - sx*sy) / denom
            a = (sy - b*sx) / n
        res = [mags[i] - (a + b*ts[i]) for i in range(n)]
    else:
        # quadratic normal equations
        s1 = sum(ts); s2 = sum(x*x for x in ts); s3 = sum(x**3 for x in ts)
        s4 = sum(x**4 for x in ts)
        sy = sum(mags)
        sy1 = sum(t*y for t, y in zip(ts, mags))
        sy2 = sum(t*t*y for t, y in zip(ts, mags))
        A = [[n, s1, s2], [s1, s2, s3], [s2, s3, s4]]
        bvec = [sy, sy1, sy2]
        # gaussian elimination 3x3
        M = [row[:] + [bvec[i]] for i, row in enumerate(A)]
        for col in range(3):
            piv = max(range(col, 3), key=lambda r: abs(M[r][col]))
            if abs(M[piv][col]) < 1e-9:
                continue
            M[col], M[piv] = M[piv], M[col]
            pv = M[col][col]
            for j in range(col, 4):
                M[col][j] /= pv
            for r in range(3):
                if r != col:
                    f = M[r][col]
                    for j in range(col, 4):
                        M[r][j] -= f * M[col][j]
        c0, c1, c2 = M[0][3], M[1][3], M[2][3]
        res = [mags[i] - (c0 + c1*ts[i] + c2*ts[i]*ts[i]) for i in range(n)]
    rms = math.sqrt(sum(r*r for r in res) / n) if n else 0.0
    return res, rms

def _fold_period(res, times, period):
    """Fold residuals on a period; return (phase-binned mean abs signal, depth)."""
    n = len(res)
    if period <= 0 or n < 8:
        return 0.0, 0.0
    nbins = max(4, min(12, n // 3))
    bins = [[] for _ in range(nbins)]
    for r, t in zip(res, times):
        ph = (t % period) / period
        b = int(ph * nbins) % nbins
        bins[b].append(r)
    binmean = [statistics.mean(b) if b else 0.0 for b in bins]
    # signal: range of binned means, and depth below median baseline
    lo = min(binmean); hi = max(binmean)
    med = statistics.median(binmean)
    depth = min(med - lo, hi - med) if (med - lo) > 0 or (hi - med) > 0 else 0.0
    return (hi - lo), abs(depth)

def _scan_periods(res, times, pmin=1.5, pmax=14.0):
    """Grid search periods; return best (period, range, depth)."""
    if len(res) < 8:
        return 0.0, 0.0, 0.0
    best = (0.0, 0.0, 0.0)
    span = times[-1] - times[0] if len(times) > 1 else 0.0
    if span <= 0:
        return 0.0, 0.0, 0.0
    pmax2 = min(pmax, max(pmin + 0.5, span * 0.9))
    steps = 48
    for i in range(steps):
        p = pmin + (pmax2 - pmin) * i / (steps - 1)
        rng, dep = _fold_period(res, times, p)
        # normalize depth by residual scale to avoid bias to long resid rms
        if dep > best[2]:
            best = (p, rng, dep)
    return best

def _max_box_sum(res):
    """Max sum of a contiguous subarray (Kadane)."""
    n = len(res)
    if n == 0:
        return 0.0, 0, 0
    best = res[0]; cur = res[0]; bi = 0; bj = 0; si = 0
    for j in range(1, n):
        if cur + res[j] < res[j]:
            cur = res[j]; si = j
        else:
            cur += res[j]
        if cur > best:
            best = cur; bi = si; bj = j
    return best, bi, bj

def _max_neg_box_sum(res):
    n = len(res)
    if n == 0:
        return 0.0, 0, 0
    inv = [-x for x in res]
    s, i, j = _max_box_sum(inv)
    return s, i, j

def _step_signal(res):
    """Best step jump: max over split of (mean(after)-mean(before))."""
    n = len(res)
    if n < 6:
        return 0.0
    best = 0.0
    pref = [0.0]*(n+1)
    for i in range(n):
        pref[i+1] = pref[i] + res[i]
    for k in range(2, n-1):
        mb = (pref[k]) / k
        ma = (pref[n]-pref[k]) / (n-k)
        d = abs(ma - mb)
        if d > best:
            best = d
    return best

def _skew(xs):
    n = len(xs)
    if n < 3:
        return 0.0
    m = statistics.mean(xs)
    var = sum((x-m)**2 for x in xs)/n
    if var <= 1e-12:
        return 0.0
    s = math.sqrt(var)
    return sum(((x-m)/s)**3 for x in xs)/n

def _kurt(xs):
    n = len(xs)
    if n < 4:
        return 0.0
    m = statistics.mean(xs)
    var = sum((x-m)**2 for x in xs)/n
    if var <= 1e-12:
        return 0.0
    s = math.sqrt(var)
    return sum(((x-m)/s)**4 for x in xs)/n - 3.0

def _features(times, mags, errs):
    n = len(mags)
    mederr = statistics.median(errs) if errs else 0.05
    res, rms2 = _detrend(mags, times, deg=1)
    # robust scale from detrended residuals (natural variability proxy)
    madres = _mad(res) or 1e-6
    medmag = statistics.median(mags)
    dev = [abs(m - medmag) for m in mags]
    madraw = _mad(dev) if n else 0.0
    range_raw = (max(mags)-min(mags)) if n else 0.0

    # normalized residual scale: rms of detrended residuals divided by robust natural scale
    # but we want a feature that flags when there's EXTRA localized structure beyond wander.
    resid_rms_over_mad = rms2 / madres

    # box sum features (on raw mags centered by median) — detect transit/step/localized bump
    c = [m - medmag for m in mags]
    possum, _, _ = _max_box_sum(c)
    negsum, _, _ = _max_neg_box_sum(c)
    boxpos_n = possum / (madres + 1e-6)
    boxneg_n = negsum / (madres + 1e-6)

    stepn = _step_signal(res) / (madres + 1e-6)

    # periodicity on detrended residuals
    p, prng, pdep = _scan_periods(res, times)
    perdepth_n = pdep / (madres + 1e-6)
    perr_n = pdep / (mederr + 1e-3) if mederr > 0 else 0.0

    # sharpness: fraction of points beyond k*mad in residuals, and max residual
    maxres = max((abs(r) for r in res), default=0.0)
    maxres_n = maxres / (madres + 1e-6)
    nout = sum(1 for r in res if abs(r) > 3*madres)
    nout_frac = nout / n if n else 0.0

    sk = _skew(c)
    ku = _kurt(c)

    # max deviation in err units (naive)
    deverr = [abs(m - medmag)/e for m, e in zip(mags, errs)] if errs else []
    maxdev_err = max(deverr) if deverr else 0.0

    span = times[-1]-times[0] if n > 1 else 0.0

    return {
        'rms_over_mad': resid_rms_over_mad,
        'boxpos': boxpos_n,
        'boxneg': boxneg_n,
        'step': stepn,
        'perdepth': perdepth_n,
        'perr': perr_n,
        'maxres': maxres_n,
        'nout': nout_frac,
        'skew': abs(sk),
        'kurt': ku,
        'madraw': madraw,
        'range_raw': range_raw,
        'mederr': mederr,
        'n': n,
        'span': span,
        'maxdev_err': maxdev_err,
    }

def _build_reference(train_curves):
    ref = defaultdict(list)
    for times, mags, errs in train_curves:
        f = _features(times, mags, errs)
        for k, v in f.items():
            ref[k].append(v)
    # robust reference scale per feature: median and MAD
    stats = {}
    for k, vals in ref.items():
        med = statistics.median(vals)
        mad = _mad(vals) or 1e-6
        stats[k] = (med, mad)
    return stats

def _zscore(feat, stats):
    z = {}
    for k, v in feat.items():
        if k in stats:
            med, mad = stats[k]
            z[k] = (v - med) / mad
        else:
            z[k] = 0.0
    return z

def rank(train_curves, test_curves):
    stats = _build_reference(train_curves)

    scores = []
    for idx, (times, mags, errs) in enumerate(test_curves):
        f = _features(times, mags, errs)
        z = _zscore(f, stats)
        # combine: anomalies show elevated localized structure relative to natural wander
        s = (0.15*z['rms_over_mad']
             + 0.28*max(z['boxpos'], z['boxneg'])
             + 0.16*z['step']
             + 0.22*max(z['perdepth'], z['perr']*0.4)
             + 0.10*z['maxres']
             + 0.05*z['nout']
             + 0.04*z['skew'])
        scores.append((s, idx))

    # stable sort: higher score first; ties by index for determinism
    scores.sort(key=lambda x: (-x[0], x[1]))
    return [idx for _, idx in scores]
