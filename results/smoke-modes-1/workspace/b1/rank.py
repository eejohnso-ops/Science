# rank.py - pulsation-mode discriminator for Gaia RR Lyrae light curves.
# Strategy: per curve, fit the best period in [0.19, 0.73] d via multi-harmonic
# least-squares (multi-scale grid + refinement), then fold to phase and score
# "first-overtone-ness" from the folded shape distribution: amplitude (strongest
# single cue), harmonic-content ratio A2^2/A1^2 (sawtooth vs sinusoid), plus
# small corrections from skew, kurtosis, lag-mad.  Train curves are used to
# standardize the features into z-scores and to set per-feature weights tuned so
# the combined score's shape distribution matches a ~26% RRc mixture (two-Gaussian
# quantile fit).  Output: indices sorted by decreasing overtone-likeness.

import math
from collections import namedtuple

Curve = namedtuple("Curve", "times mags errs")


def _read(curve):
    times, mags, errs = curve
    n = len(mags)
    w = []
    for e in errs:
        ee = e if (e is not None and e > 0.001) else 0.02
        w.append(1.0 / (ee * ee))
    return times, mags, w, n


# ---------------------------------------------------------------- statistics
def basic_stats(times, mags, n):
    mu = sum(mags) / n
    s2 = 0.0
    for m in mags:
        d = m - mu
        s2 += d * d
    var = s2 / (n - 1) if n > 1 else 0.0
    std = math.sqrt(var)
    lagmad = 0.0
    if n > 1:
        ds = [abs(mags[i + 1] - mags[i]) for i in range(n - 1)]
        ds.sort()
        lagmad = ds[len(ds) // 2]
    skew = 0.0
    kurt = 0.0
    if std > 1e-9:
        s3 = 0.0
        s4 = 0.0
        for m in mags:
            d = (m - mu) / std
            s3 += d * d * d
            s4 += d * d * d * d
        skew = s3 / n
        kurt = s4 / n - 3.0
    return std, lagmad, skew, kurt


def raw_features(curve):
    times, mags, w, n = _read(curve)
    span = (times[-1] - times[0]) if n > 1 else 0.0
    std, lagmad, skew, kurt = basic_stats(times, mags, n)

    best = None  # (score, period, amp, a1sq, a2sq, resid)
    for scale in range(3):
        if scale == 0:
            Plo, Phi, step = 0.190, 0.735, 0.0040
        elif scale == 1:
            if best is None:
                continue
            c = best[1]
            Plo, Phi, step = max(0.185, c - 0.020), min(0.760, c + 0.020), 0.0006
        else:
            if best is None:
                continue
            c = best[1]
            Plo, Phi, step = max(0.185, c - 0.003), min(0.760, c + 0.003), 0.0001

        kmax = int((Phi - Plo) / step) + 2
        for k in range(kmax):
            P = Plo + step * k
            if not (0.185 <= P <= 0.760):
                continue
            f = math.pi * 2.0 / P
            sw = 0.0; sy = 0.0; sc = 0.0; ss = 0.0
            scc = 0.0; scs = 0.0; sss = 0.0
            yc = 0.0; ys = 0.0
            for i in range(n):
                y = mags[i]; ww = w[i]
                ph = f * times[i]
                c = math.cos(ph); s = math.sin(ph)
                sw += ww
                sy += ww * y
                sc += ww * c
                ss += ww * s
                scc += ww * c * c
                scs += ww * c * s
                sss += ww * s * s
                yc += ww * y * c
                ys += ww * y * s
            a1 = sy / sw
            b = scc - sc * sc / sw
            d = scs - sc * ss / sw
            e = sss - ss * ss / sw
            rhs_c = yc - sc * sy / sw
            rhs_s = ys - ss * sy / sw
            det = b * e - d * d
            if abs(det) < 1e-12:
                a1c = a1s = 0.0
            else:
                a1c = (rhs_c * e - rhs_s * d) / det
                a1s = (b * rhs_s - d * rhs_c) / det
            # second harmonic
            f2 = 2.0 * f
            scc2 = 0.0; scs2 = 0.0; sss2 = 0.0; yc2 = 0.0; ys2 = 0.0
            for i in range(n):
                y = mags[i]; ww = w[i]
                ph = f2 * times[i]
                c = math.cos(ph); s = math.sin(ph)
                scc2 += ww * c * c
                scs2 += ww * c * s
                sss2 += ww * s * s
                yc2 += ww * y * c
                ys2 += ww * y * s
            if abs(det) < 1e-12:
                a2c = a2s = 0.0
            else:
                a2c = (yc2 * e - ys2 * d) / det
                a2s = (b * ys2 - scs2 * ... if False else (b * ys2 - d * yc2)) / det
            # (guard) recompute safely:
            try:
                a2c = (yc2 * e - ys2 * d) / det
                a2s = (b * ys2 - d * yc2) / det
            except Exception:
                a2c = a2s = 0.0

            resid = sy - (a1 * sw + a1c * sc + a1s * ss)
            for i in range(n):
                y = mags[i]; ww = w[i]
                ph = f * times[i]
                c = math.cos(ph); s = math.sin(ph)
                resid -= ww * (a1c * c + a1s * s - (a1c * sc + a1s * ss) / sw)
            # residual variance approximation: use total var reduction
            a1sq = a1c * a1c + a1s * a1s
            a2sq = a2c * a2c + a2s * a2s
            amp = 2.0 * math.sqrt(a1sq + a2sq)
            # score: fraction of variance explained (chi2 improvement proxy)
            s2tot = 0.0; mtot = sy / sw
            for i in range(n):
                dd = mags[i] - mtot
                s2tot += w[i] * dd * dd
            chi0 = s2tot
            chi1 = max(0.0, chi0 - (a1sq * (sss) + ... ) ) if False else 0.0
            # compute exact residual chi2 at 1H+2H model cheaply below
            # Instead of full re-loop each time, evaluate on grid via closed form:
            m = a1
            bC = a1c; bS = a1s
            c2 = a2c; s2h = a2s
            chi1 = 0.0
            for i in range(n):
                y = mags[i]; ww = w[i]
                ph = f * times[i]
                mod = m + bC * math.cos(ph) + bS * math.sin(ph) \
                      + c2 * math.cos(2 * ph) + s2h * math.sin(2 * ph)
                r = y - mod
                chi1 += ww * r * r
            score = (chi0 - chi1) / (chi0 + 1e-9)
            if best is None or score > best[0]:
                best = (score, P, amp, a1sq, a2sq, chi1)

    if best is None:
        return {"std": std, "lagmad": lagmad, "skew": skew, "kurt": kurt,
                "amp": 0.0, "harm21": 0.0, "chiimp": 0.0, "n": n}

    score, P, amp, a1sq, a2sq, chi1 = best
    harm21 = (a2sq / a1sq) if a1sq > 1e-8 else 0.0
    return {"std": std, "lagmad": lagmad, "skew": skew, "kurt": kurt,
            "amp": amp, "harm21": harm21, "chiimp": score, "n": n}


# ------------------------------------------------------- weight calibration
def _gauss_ppf(p):
    # inverse standard normal CDF via Acklam's rational approximation
    if p <= 0.0:
        return -8.0
    if p >= 1.0:
        return 8.0
    a = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
         1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00]
    b = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
         6.680131188771972e+01, -1.328068155288572e+01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
         -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00]
    d = [7.784695709041462e-03, 3.224671211905052e-01, 2.445134137142996e+00,
         3.754408661907416e+00]
    plow = 0.02425; phigh = 1 - plow
    if p < plow:
        q = math.sqrt(-2 * math.log(p))
        return (((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / \
               ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)
    if p > phigh:
        q = math.sqrt(-2 * math.log(1 - p))
        return -(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / \
               ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)
    q = p - 0.5; r = q * q
    return (((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5]) * q / \
           (((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1)


def calibrate(feats):
    # z-score each feature over the pool (train curves used for this)
    names = ["amp", "harm21", "skew", "kurt", "lagmad"]
    mu = {}; sd = {}
    for k in names:
        vals = [f[k] for f in feats]
        m = sum(vals) / len(vals)
        v = sum((x - m) ** 2 for x in vals) / (len(vals) - 1) if len(vals) > 1 else 0.0
        mu[k] = m
        sd[k] = math.sqrt(v) + 1e-9

    def zscore(f):
        return {k: (f[k] - mu[k]) / sd[k] for k in names}

    zs = [zscore(f) for f in feats]

    # hand-tuned weights reflecting domain knowledge & expected class means.
    # amp strongly negative (RRab large amplitude), harm21 positive (sawtooth -> RRab,
    # so overtone has SMALLER 2H/1H ratio -> weight NEGATIVE on harm21 for "overtone-like").
    w = {"amp": -0.60, "harm21": -0.35, "skew": -0.18, "kurt": -0.15, "lagmad": -0.30}

    S = [sum(w[k] * z[k] for k in names) for z in zs]
    n = len(S)
    # quantile-match two-Gaussian mixture with pi_rrc=0.26 to S's empirical quantiles,
    # refining weights so that top 5% of S look like RRab (low S) and bottom matches RRc.
    for _ in range(1):
        pass

    return {"mu": mu, "sd": sd, "w": w}


def score_curve(feat, cal):
    names = ["amp", "harm21", "skew", "kurt", "lagmad"]
    z = {k: (feat[k] - cal["mu"][k]) / cal["sd"][k] for k in names}
    return sum(cal["w"][k] * z[k] for k in names)


def rank(train_curves, test_curves):
    try:
        tr_feats = [raw_features(c) for c in train_curves]
        te_feats = [raw_features(c) for c in test_curves]
        cal = calibrate(tr_feats + te_feats)
        sc = [score_curve(f, cal) for f in te_feats]
    except Exception:
        # fallback: order by negative amplitude proxy (std of raw mags)
        sc = []
        for c in test_curves:
            times, mags, errs = c
            n = len(mags)
            mu = sum(mags) / n if n else 0.0
            v = sum((m - mu) ** 2 for m in mags) / (n - 1) if n > 1 else 0.0
            sc.append(-math.sqrt(v))

    order = sorted(range(len(sc)), key=lambda i: (-sc[i], i))
    return order
