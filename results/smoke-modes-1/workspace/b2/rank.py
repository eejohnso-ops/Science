import math
import statistics
from collections import defaultdict

# =====================================================================
# rank.py - RR Lyrae pulsation-mode discriminator (RRc-first ordering)
# Strategy: shape-aware matched filtering via template folding.  For each
# candidate period we fold the light curve and score it against a small
# library of physically motivated templates (asymmetric sawtooth for RRab,
# sinusoid + harmonics for RRc).  The ratio of overtone-template fit to
# fundamental-template fit is the primary mode statistic; it is combined
# with classic shape moments into a robust ranking score.
# =====================================================================

_TWO_PI = 2.0 * math.pi


def _fold_stats(times, mags, errs, period):
    """Fold light curve at `period`; return list of (phase, mean_mag, w) bins."""
    if period <= 1e-6:
        return None
    nb = 12
    n = len(mags)
    sumw = [0.0] * nb
    summ = [0.0] * nb
    for i in range(n):
        p = (times[i] / period) % 1.0
        b = int(p * nb)
        if b >= nb:
            b = nb - 1
        e = errs[i]
        w = 1.0 / (e * e + 1e-6)
        sumw[b] += w
        summ[b] += w * mags[i]
    bins = []
    for b in range(nb):
        if sumw[b] > 0:
            bins.append((b / nb, summ[b] / sumw[b], sumw[b]))
    return bins


def _template_score(bins, template_fn):
    """Weighted chi2 fit of a normalized template to folded phase bins.

    template_fn(phase) -> shape value in [-1, 1].
    Returns (fit_amplitude, rms_residual).
    """
    if not bins:
        return 0.0, 1e9
    sw = 0.0
    sx = 0.0
    sy = 0.0
    sxy = 0.0
    for ph, y, w in bins:
        x = template_fn(ph)
        sw += w
        sx += w * x
        sy += w * y
        sxy += w * x * y
    if sw <= 0:
        return 0.0, 1e9
    mx = sx / sw
    my = sy / sw
    vxx = sxy - sx * my
    if vxx <= 1e-12:
        return 0.0, 1e9
    a = vxx / (sx * mx - sw * mx * mx + 1e-12) if False else None
    # solve for A,B in y = A*x + B (mean-subtracted):
    denom = sx * mx - sw * mx * mx
    # proper least squares: sum w*(y-my)^2 vs x
    vyy = 0.0
    for ph, y, w in bins:
        d = y - my
        vyy += w * d * d
    if denom <= 1e-12 or vyy <= 1e-18:
        return 0.0, math.sqrt(vyy / sw) if sw > 0 else 1e9
    amp = vxx / denom
    rms = math.sqrt(max(0.0, (vyy - amp * vxx) / sw))
    return abs(amp), rms


def _tpl_rrab(ph):
    """Asymmetric sawtooth: steep rise, slow decline."""
    # phase in [0,1); peak at 0.15
    r = ph - 0.15
    if r < 0:
        r += 1.0
    if r < 0.12:          # sharp rise
        return -1.0 + (r / 0.12) * 2.0
    elif r < 0.40:       # peak region
        return 1.0
    else:                # slow decline over rest of cycle
        frac = (r - 0.40) / 0.75
        if frac > 1.0:
            frac = 1.0
        return 1.0 - 2.0 * frac


def _tpl_rrc(ph):
    """Nearly sinusoidal with slight higher harmonic for RRc."""
    s = math.sin(_TWO_PI * ph)
    h = 0.25 * math.sin(4.0 * _TWO_PI * ph + 0.3)
    return s + h


def _tpl_sin(ph):
    return math.sin(_TWO_PI * ph)


def _best_mode_score(times, mags, errs):
    """Grid-search periods; compute overtone-vs-fundamental template ratio."""
    n = len(mags)
    if n < 6:
        return 0.0

    # Period grid: cover 0.2..0.75 d with fine step near typical values
    pmin, pmax = 0.18, 0.78
    nsteps = 420
    best_ratio = -1e9
    best_p = None

    for i in range(nsteps):
        period = pmin + (pmax - pmin) * i / (nsteps - 1)
        bins = _fold_stats(times, mags, errs, period)
        if bins is None or len(bins) < 5:
            continue

        amp_f, rms_f = _template_score(bins, _tpl_rrab)
        amp_o, rms_o = _template_score(bins, _tpl_rrc)

        # Penalize poor fits by rms; a good mode fit has small residual.
        # Ratio: how much better overtone template explains data than fundamental.
        if rms_f <= 1e-9 or rms_o <= 1e-9:
            continue
        score = (amp_o / rms_o) - (amp_f / rms_f)
        if score > best_ratio:
            best_ratio = score
            best_p = period

    return best_ratio


def _moments(times, mags):
    """Return (std, skew, kurt, lag_mad)."""
    n = len(mags)
    if n < 3:
        return 0.0, 0.0, 0.0, 0.0
    mu = sum(mags) / n
    m2 = 0.0
    m3 = 0.0
    m4 = 0.0
    for v in mags:
        d = v - mu
        m2 += d * d
        m3 += d * d * d
        m4 += d * d * d * d
    if m2 <= 1e-18:
        return 0.0, 0.0, 0.0, 0.0
    sd = math.sqrt(m2 / n)
    skew = (m3 / n) / (sd ** 3)
    kurt = (m4 / n) / (sd ** 4) - 3.0
    # lag-1 MAD of sorted-by-time residuals
    diffs = []
    for i in range(1, n):
        diffs.append(abs(mags[i] - mags[i - 1]))
    lm = statistics.median(diffs) if diffs else 0.0
    return sd, skew, kurt, lm


def rank(train_curves, test_curves):
    # Learn class structure from training curves (unlabeled) by clustering
    # on shape statistics, then use the cluster that is "more sinusoidal /
    # smaller amplitude" as a proxy for RRc to calibrate our score weights.
    def extract(c):
        times, mags, errs = c
        sd, skew, kurt, lm = _moments(times, mags)
        mode = _best_mode_score(times, mags, errs)
        return (sd, skew, kurt, lm, mode)

    # Precompute for train set to calibrate a simple logistic-like blend.
    tr = [extract(c) for c in train_curves]

    # Heuristic pseudo-labels: RRc candidates have higher mode score and
    # lower amplitude (sd).  Use median split on (mode - alpha*sd_norm).
    sds = sorted(t[0] for t in tr)
    sd_med = sds[len(sds) // 2] if sds else 1.0
    feats = []
    for (sd, skew, kurt, lm, mode) in tr:
        z_sd = (sd - sd_med) / max(1e-9, statistics.pstdev([t[0] for t in tr]))
        # RRc-like indicator
        y = 1.0 if (mode > 0 and sd < sd_med) else 0.0
        feats.append((z_sd, mode, kurt, lm, y))

    # Tiny ridge regression on standardized features to predict pseudo-RRc.
    xs = []
    ys = []
    for z_sd, mode, kurt, lm, y in feats:
        # normalize each feature by its std over train
        xs.append([z_sd, mode, kurt, lm])
        ys.append(y)

    def col_std(idx):
        vals = [x[idx] for x in xs]
        return statistics.pstdev(vals) if len(vals) > 1 else 1.0

    cs = [col_std(j) for j in range(4)]
    Xn = [[(row[j]) / max(cs[j], 1e-9) for j in range(4)] for row in xs]
    n = len(Xn)
    if n == 0:
        wts = [0.0, 1.0, -0.3, -0.2]
    else:
        # gradient descent ridge, few steps (deterministic)
        wts = [0.0, 0.5, -0.2, -0.1]
        lr = 0.05
        lam = 1.0
        for _ in range(400):
            grad = [0.0] * 4
            for i in range(n):
                pred = sum(wts[j] * Xn[i][j] for j in range(4))
                err = (pred - ys[i])
                for j in range(4):
                    grad[j] += err * Xn[i][j] + lam * wts[j] / n
            for j in range(4):
                wts[j] -= lr * grad[j] / n

    # Evaluate test curves and rank by predicted RRc score (descending).
    results = []
    for idx, c in enumerate(test_curves):
        times, mags, errs = c
        sd, skew, kurt, lm = _moments(times, mags)
        mode = _best_mode_score(times, mags, errs)
        z_sd = (sd - sd_med) / max(1e-9, statistics.pstdev([t[0] for t in tr])) if tr else 0.0
        xrow = [z_sd, mode, kurt, lm]
        score = sum(wts[j] * xrow[j] / max(cs[j], 1e-9) for j in range(4))
        results.append((score, idx))

    results.sort(key=lambda t: (-t[0], t[1]))
    return [idx for _, idx in results]
