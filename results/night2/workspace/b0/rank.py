import math
import statistics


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


def _polyfit_resid(mags, times):
    """Linear detrend (mag vs time); return residuals and rms."""
    n = len(mags)
    if n < 3:
        med = _median(mags)
        res = [m - med for m in mags]
        rms = math.sqrt(sum(r * r for r in res) / n) if n else 0.0
        return res, rms
    tmean = sum(times) / n
    ts = [t - tmean for t in times]
    sy = sum(mags)
    sxy = sum(t * y for t, y in zip(ts, mags))
    sxx = sum(t * t for t in ts)
    if sxx > 1e-12:
        b = sxy / sxx
    else:
        b = 0.0
    a = sy / n - b * 0.0
    res = [mags[i] - (a + b * ts[i]) for i in range(n)]
    rms = math.sqrt(sum(r * r for r in res) / n) if n else 0.0
    return res, rms


def _max_box_sum(res):
    """Max contiguous subarray sum."""
    n = len(res)
    if n == 0:
        return 0.0
    best = res[0]
    cur = res[0]
    for j in range(1, n):
        if cur + res[j] < res[j]:
            cur = res[j]
        else:
            cur += res[j]
        if cur > best:
            best = cur
    return best


def _step_signal(res):
    """Best mean-shift magnitude across a split point."""
    n = len(res)
    if n < 6:
        return 0.0
    best = 0.0
    pref = [0.0] * (n + 1)
    for i in range(n):
        pref[i + 1] = pref[i] + res[i]
    for k in range(2, n - 1):
        mb = pref[k] / k
        ma = (pref[n] - pref[k]) / (n - k)
        d = abs(ma - mb)
        if d > best:
            best = d
    return best


def _fold_depth(res, times, period):
    n = len(res)
    if period <= 0 or n < 8:
        return 0.0
    nbins = max(4, min(12, n // 3))
    bins = [[] for _ in range(nbins)]
    for r, t in zip(res, times):
        ph = (t % period) / period
        b = int(ph * nbins) % nbins
        bins[b].append(r)
    binmean = [_median(b) if b else 0.0 for b in bins]
    lo = min(binmean)
    hi = max(binmean)
    med = _median(binmean)
    return abs(min(med - lo, hi - med))


def _scan_periods(res, times):
    if len(res) < 8:
        return 0.0
    span = times[-1] - times[0] if len(times) > 1 else 0.0
    if span <= 0:
        return 0.0
    pmin = 1.5
    pmax = min(14.0, max(pmin + 0.5, span * 0.9))
    best = 0.0
    steps = 40
    for i in range(steps):
        p = pmin + (pmax - pmin) * i / (steps - 1)
        dep = _fold_depth(res, times, p)
        if dep > best:
            best = dep
    return best


def _skew(xs):
    n = len(xs)
    if n < 3:
        return 0.0
    m = statistics.mean(xs)
    var = sum((x - m) ** 2 for x in xs) / n
    if var <= 1e-12:
        return 0.0
    s = math.sqrt(var)
    return sum(((x - m) / s) ** 3 for x in xs) / n


def _robust_sigma(res):
    """Robust scale of residuals (MAD-based sigma)."""
    m = _median(res)
    mad = _mad([abs(r - m) for r in res])
    return mad * 1.4826 if mad > 0 else 1e-6


def _features(times, mags, errs):
    n = len(mags)
    if n == 0:
        return {}
    mederr = statistics.median(errs) if errs else 0.05
    medmag = _median(mags)

    dev = [abs(m - medmag) for m in mags]
    mad_raw = _mad(dev)
    maxdev_raw = max(dev) if dev else 0.0
    range_raw = (max(mags) - min(mags)) if n > 1 else 0.0

    res, rms2 = _polyfit_resid(mags, times)
    sigma_res = _robust_sigma(res) or 1e-6
    mad_res = _mad(res) or 1e-6

    c = [m - medmag for m in mags]
    possum = _max_box_sum(c)
    negsum = _max_box_sum([-x for x in c])
    boxsum = max(possum, negsum)

    stepn = _step_signal(res)
    perdep = _scan_periods(res, times)

    maxres = max((abs(r) for r in res), default=0.0)
    nout = sum(1 for r in res if abs(r) > 3 * mad_res)
    sk = abs(_skew(c))

    deverr = [abs(m - medmag) / e for m, e in zip(mags, errs)] if errs else []
    maxdev_err = max(deverr) if deverr else 0.0

    # normalized localized-structure scores (scale-free vs natural wander)
    box_n = boxsum / (mad_res + 1e-6)
    step_n = stepn / (mad_res + 1e-6)
    per_n = perdep / (mad_res + 1e-6)
    maxres_n = maxres / (mad_res + 1e-6)
    rms_over_mad = rms2 / (mad_res + 1e-6)

    return {
        'mad_raw': mad_raw,
        'maxdev_raw': maxdev_raw,
        'range_raw': range_raw,
        'rms_res': rms2,
        'box_n': box_n,
        'step_n': step_n,
        'per_n': per_n,
        'maxres_n': maxres_n,
        'nout': nout / n if n else 0.0,
        'skew': sk,
        'mederr': mederr,
        'n': n,
        'maxdev_err': maxdev_err,
        'rms_over_mad': rms_over_mad,
    }


def _build_reference(train_curves):
    ref = {}
    keys = None
    rows = []
    for times, mags, errs in train_curves:
        f = _features(times, mags, errs)
        if not f:
            continue
        if keys is None:
            keys = list(f.keys())
        rows.append(f)
    stats = {}
    if not keys or not rows:
        return stats
    for k in keys:
        vals = [r[k] for r in rows if isinstance(r.get(k), (int, float))]
        if not vals:
            continue
        med = statistics.median(vals)
        mad = _mad(vals) or 1e-6
        stats[k] = (med, mad)
    return stats


def _zscore(feat, stats):
    z = {}
    for k, v in feat.items():
        if isinstance(v, (int, float)):
            if k in stats:
                med, mad = stats[k]
                z[k] = (float(v) - med) / mad
            else:
                z[k] = 0.0
    return z


def rank(train_curves, test_curves):
    stats = _build_reference(train_curves)

    scores = []
    for idx, (times, mags, errs) in enumerate(test_curves):
        f = _features(times, mags, errs)
        z = _zscore(f, stats)

        # Raw global features help separate genuinely more-variable stars.
        raw = (0.18 * z['mad_raw']
               + 0.14 * z['maxdev_raw']
               + 0.14 * z['range_raw'])

        # Localized structure normalized by natural wander: the planted signal.
        struct = (0.22 * max(z['box_n'], z['step_n'], z['per_n'])
                  + 0.12 * z['maxres_n']
                  + 0.08 * z['rms_over_mad']
                  + 0.04 * z['nout']
                  + 0.05 * z['skew'])

        s = raw + struct
        scores.append((s, idx))

    scores.sort(key=lambda x: (-x[0], x[1]))
    return [idx for _, idx in scores]
