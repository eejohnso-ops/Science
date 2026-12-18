# rank.py - planted-anomaly detector for Gaia DR1 light curves.
# Detrend each curve with a robust running median (removes natural wander),
# then score localized excursions and four shapes in MAD units, calibrated
# against the clean training pool.

import math
import statistics as _st


def _med(xs):
    return _st.median(xs) if xs else 0.0


def _mad_of(xs, med=None):
    if not xs:
        return 1e-9
    if med is None:
        med = _st.median(xs)
    d = _st.median([abs(x - med) for x in xs])
    return d if d > 1e-9 else 1e-9


def _prep(curves):
    out = []
    for c in curves:
        t, m, e = list(c[0]), list(c[1]), list(c[2])
        n = len(t)
        med = _med(m)
        mad = _mad_of(m, med)
        span = (t[-1] - t[0]) if n else 0.0
        out.append((t, m, e, n, med, mad, span))
    return out


def _running_median(t, m):
    """Robust local baseline via centered running median window ~ n//4."""
    n = len(m)
    if n < 3:
        return list(m)
    half = max(2, n // 8)
    base = []
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        w = [m[j] for j in range(lo, hi)]
        base.append(_med(w))
    return base


def _resid_mad(t, m):
    n = len(m)
    if n < 3:
        return list(m), 1e-9
    med = _med(m)
    mad = _mad_of(m, med)
    r = [x - med for x in m]
    return r, mad


def _local_resid(t, m):
    """Residual vs running median baseline (removes slow wander)."""
    n = len(m)
    if n < 3:
        return list(m)
    base = _running_median(t, m)
    return [m[i] - base[i] for i in range(n)]


def _scale_by_mad(xs):
    med = _med(xs)
    mad = _mad_of(xs, med)
    return [(x - med) / mad for x in xs], mad


def _flare_score(z):
    if not z:
        return 0.0
    mn = min(z)
    mx = max(z)
    # brightening flare => negative dip (lower mag). take stronger excursion dir.
    best = 0.0
    for direction, ext in ((mn, -1), (mx, 1)):
        depth = abs(direction)
        if depth < 1.5:
            continue
        ei = z.index(ext) if direction == mn else z.index(mx)
        left = z[max(0, ei - 4):ei]
        right = z[ei + 1:min(len(z), ei + 8)]
        lb = _med(left) if left else 0.0
        rb = _med(right) if right else 0.0
        rise = abs(lb - ext)
        decay = abs(rb - ext)
        tot = rise + decay + 1e-9
        asym = (rise - decay) / tot
        val = depth * max(0.25, 0.25 + 0.75 * asym)
        if val > best:
            best = val
    return best


def _box_run_score(z, minlen=1, maxlen=9):
    n = len(z)
    if n < 3:
        return 0.0
    best = 0.0
    for i in range(n):
        for L in range(minlen, min(maxlen, n - i) + 1):
            seg = z[i:i + L]
            sm = _med(seg)
            sdepth = abs(sm)
            if sdepth < 1.0:
                continue
            lb = z[i - 1] if i > 0 else 0.0
            rb = z[i + L] if i + L < n else 0.0
            boxiness = max(0.0, 1.0 - (abs(lb) + abs(rb)) / (sdepth * L + 1e-9))
            val = sdepth * math.sqrt(L) * boxiness
            if val > best:
                best = val
    return best


def _step_score(z):
    n = len(z)
    if n < 6:
        return 0.0
    best = 0.0
    for k in range(3, n - 2):
        a = _med(z[:k])
        b = _med(z[k:])
        d = abs(a - b)
        frac = min(k, n - k) / n
        val = d * math.sqrt(frac + 0.15)
        if val > best:
            best = val
    return best


def _eclipse_score(t, m, med, mad):
    n = len(m)
    span = t[-1] - t[0] if n else 0.0
    if n < 8 or span < 3:
        return 0.0
    best = 0.0
    p = 2.0
    while p <= 12.5:
        ph = [(ti % p) / p for ti in t]
        nb = max(4, min(n // 3, int(p * 4)))
        bins = [[] for _ in range(nb)]
        for i in range(n):
            b = int(ph[i] * nb)
            if b >= nb:
                b = nb - 1
            bins[b].append(m[i])
        for b in bins:
            if 2 <= len(b) <= n * 0.45:
                bm = _med(b)
                d = (bm - med) / mad
                if d > best:
                    best = d
        p *= 1.2
    return max(0.0, best)


def _concentration(z):
    """How concentrated the extreme deviations are (localized event signature)."""
    n = len(z)
    if n < 4:
        return 0.0
    a = sorted((abs(x) for x in z), reverse=True)
    k = max(2, n // 10)
    topk = sum(a[:k]) / k
    rest = _med(a[k:]) if len(a) > k else 0.0
    return topk * max(0.0, topk - rest)


def _maxdev(z):
    return max((abs(x) for x in z), default=0.0)


def _features(curve):
    t, m, e, n, med, mad, span = curve
    # raw global MAD-unit residuals
    zg, _ = _scale_by_mad(m)
    # detrended (running-median) residuals, scaled by their own MAD
    lr = _local_resid(t, m)
    zl, lmadscale = _scale_by_mad(lr)

    flare = _flare_score(zl)
    boxpos = _box_run_score(zl)
    boxneg = _box_run_score([-x for x in zl])
    step = _step_score(zl)
    ecl = _eclipse_score(t, m, med, mad)
    conc = _concentration(zl)
    maxdev_l = _maxdev(zl)
    maxdev_g = _maxdev(zg)
    # ratio of local scatter to global: anomalies inflate local residual MAD
    scat_ratio = lmadscale / mad if mad > 0 else 1.0

    return (flare, boxpos, boxneg, step, ecl, conc, maxdev_l, maxdev_g,
            scat_ratio, n, span)


def rank(train_curves, test_curves):
    train = _prep(train_curves)
    test = _prep(test_curves)

    ftr = [_features(c) for c in train]
    fte = [_features(c) for c in test]

    nf = len(ftr[0])
    fm, fs = [], []
    for j in range(nf):
        col = [f[j] for f in ftr]
        mm = _med(col)
        sd = _mad_of(col, mm)
        fm.append(mm)
        fs.append(sd if sd > 1e-9 else 1.0)

    # shape scores + localization dominate; n/span slightly penalized.
    weights = [0.20, 0.16, 0.14, 0.14, 0.10, 0.16, 0.14, 0.04, 0.10, -0.03, -0.02]

    scored = []
    for idx, f in enumerate(fte):
        s = 0.0
        for j in range(nf):
            z = (f[j] - fm[j]) / fs[j]
            w = weights[j]
            if j <= 8:
                # positive-direction features: only reward above-train values
                s += w * max(0.0, z)
            else:
                s += w * z
        scored.append((s, idx))

    scored.sort(key=lambda x: -x[0])
    return [i for _, i in scored]
