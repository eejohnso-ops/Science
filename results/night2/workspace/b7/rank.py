# rank.py - planted-anomaly detector for Gaia DR1 light curves.
# Core insight: global stats barely separate planted/clean (MAD ~0.15 both, max|z| 98 vs 92).
# Signal = COHERENT localized deviation from the curve's OWN local baseline.
# Compute residuals vs moving median, find best contiguous same-sign run significance.

import math
import statistics


def _mad(vals):
    if not vals:
        return 0.0
    m = statistics.median(vals)
    d = sorted(abs(v - m) for v in vals)
    n = len(d)
    if n == 0:
        return 0.0
    med = d[n // 2] if n % 2 else 0.5 * (d[n // 2 - 1] + d[n // 2])
    return 1.4826 * med


def _median(vals):
    return statistics.median(vals) if vals else 0.0


def _quantile(sorted_vals, q):
    n = len(sorted_vals)
    if n == 0:
        return 0.0
    pos = q * (n - 1)
    lo = int(math.floor(pos))
    hi = min(n - 1, lo + 1)
    frac = pos - lo
    return sorted_vals[lo] * (1 - frac) + sorted_vals[hi] * frac


def _safe_float(v):
    if v is None:
        return 0.0
    try:
        f = float(v)
    except (TypeError, ValueError):
        return 0.0
    if math.isnan(f) or math.isinf(f):
        return 0.0
    return f


def _local_residual_score(times, mags, mad, n):
    """Compute residuals from moving-median baseline, then find the most significant
    contiguous run of same-sign deviation. This captures all anomaly shapes:
    flare (dip then recovery), transit (box dip), eclipse (repeated dips), step (level shift).
    
    Score = max over runs of: (mean_dev_in_run / mad) * sqrt(run_len / n)
    """
    if mad < 1e-9 or n < 5:
        return 0.0

    # Moving median baseline with window ~7% of n, min 3
    win = max(3, min(n, int(0.07 * n)))
    half = win // 2

    resid = []
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        loc_med = _median(mags[lo:hi])
        resid.append(mags[i] - loc_med)

    if not resid:
        return 0.0

    # Find best contiguous run of same-sign deviation
    best_score = 0.0
    i = 0
    while i < n:
        sign_pos = resid[i] >= 0
        j = i
        # Extend run while same sign (allow small opposite-sign dips within run)
        while j + 1 < n:
            next_sign_pos = resid[j + 1] >= 0
            if next_sign_pos == sign_pos:
                j += 1
            elif j > i and abs(resid[j + 1]) < 0.3 * mad and (j + 2 < n and (resid[j + 2] >= 0) == sign_pos):
                # Small gap of opposite sign, skip it
                j += 1
            else:
                break

        run_len = j - i + 1
        if run_len >= 2:
            run_resids = resid[i:j + 1]
            mean_dev = statistics.fmean(run_resids)
            abs_mean = abs(mean_dev)
            max_abs = max(abs(r) for r in run_resids)

            if abs_mean > 0.5 * mad:
                sig_mean = abs_mean / mad
                coh_factor = math.sqrt(run_len / n)
                # Also reward if the run has high internal consistency (low variance relative to mean)
                score = sig_mean * coh_factor
                if score > best_score:
                    best_score = score

        i = j + 1

    return min(best_score, 25.0)


def _direct_deviation_run_score(times, mags, mad, n):
    """Simpler: deviations from global median, find best contiguous same-sign run."""
    if mad < 1e-9 or n < 5:
        return 0.0

    base = _median(mags)
    dev = [m - base for m in mags]

    best_score = 0.0
    i = 0
    while i < n:
        sign_pos = dev[i] >= 0
        j = i
        while j + 1 < n and (dev[j + 1] >= 0) == sign_pos:
            j += 1

        run_len = j - i + 1
        if run_len >= 2:
            run_devs = dev[i:j + 1]
            mean_abs = abs(statistics.fmean(run_devs))
            max_abs = max(abs(d) for d in run_devs)

            if mean_abs > mad:
                sig = mean_abs / mad
                coh = math.sqrt(run_len / n)
                score = sig * coh
                if score > best_score:
                    best_score = score

        i = j + 1

    return min(best_score, 25.0)


def _max_local_excess(times, mags, mad, n):
    """For each point, compute deviation from local median baseline (excluding self).
    Score = max single-point excess / mad, but only if neighbors also elevated."""
    if mad < 1e-9 or n < 5:
        return 0.0

    best = 0.0
    half = max(1, min(n // 4, 5))

    for i in range(half, n - half):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        neighbors = mags[lo:i] + mags[i + 1:hi]
        if not neighbors:
            continue
        loc_med = _median(neighbors)
        excess = abs(mags[i] - loc_med) / mad

        # Require neighbors also somewhat elevated in same direction for coherence
        same_side = sum(1 for nm in neighbors if (nm - loc_med > 0.5 * mad and mags[i] - loc_med > 0) or
                        (nm - loc_med < -0.5 * mad and mags[i] - loc_med < 0))
        frac_same = same_side / len(neighbors) if neighbors else 0.0

        score = excess * (0.5 + frac_same)
        if score > best:
            best = score

    return min(best, 20.0)


def _step_jump_score(times, mags, mad, n):
    """Best split point where median of first half differs significantly from second."""
    if mad < 1e-9 or n < 8:
        return 0.0

    best = 0.0
    lo = max(3, n // 5)
    hi = min(n - 3, (4 * n) // 5)
    if lo > hi:
        return 0.0

    for k in range(lo, hi + 1):
        a_med = _median(mags[:k])
        b_med = _median(mags[k:])
        diff = abs(b_med - a_med) / mad
        if diff > best:
            best = diff

    return min(best, 20.0)


def _periodic_dip_score(times, mags, mad, n):
    """Fold at periods 2-12 days; measure concentrated dimming."""
    if mad < 1e-9 or n < 8:
        return 0.0

    base = _median(mags)
    dev = [m - base for m in mags]
    span = times[-1] - times[0] if n >= 2 else 0.0
    if span < 4:
        return 0.0

    best = 0.0
    step = max(0.5, span / 50)
    p = 2.0
    while p <= 12.0 + 1e-9:
        if p > span * 0.7:
            break
        phases = [((t - times[0]) % p) / p for t in times]
        nbins = 8
        bins = [[] for _ in range(nbins)]
        for ph, d in zip(phases, dev):
            b = min(nbins - 1, int(ph * nbins))
            bins[b].append(d)

        # Count how many bins have positive (dimming) median deviation
        pos_bins = 0
        total_depth = 0.0
        count = 0
        for bvals in bins:
            if not bvals:
                continue
            med_b = _median(bvals)
            if med_b > 0.5 * mad:
                pos_bins += 1
                total_depth += med_b * len(bvals)
            count += len(bvals)

        if count == 0 or pos_bins < 2:
            p += step
            continue

        avg_depth = total_depth / count
        sig = avg_depth / mad
        # Periodicity bonus: multiple bins showing dimming suggests eclipses
        score = sig * min(pos_bins, 3)
        if score > best:
            best = score
        p += step

    return min(best, 20.0)


def _skew_excess(times, mags, mad, n):
    """Skewness of deviations from median — flares/steps create asymmetry."""
    if mad < 1e-9 or n < 6:
        return 0.0

    base = _median(mags)
    dev = [m - base for m in mags]
    n_d = len(dev)
    if n_d < 4:
        return 0.0

    # Third moment / (std)^3 approximation
    mean_dev = statistics.fmean(dev)
    var = statistics.pvariance(dev) if n_d > 1 else 0.0
    std = math.sqrt(var) if var > 0 else mad
    if std < 1e-9:
        return 0.0

    skew = sum((d - mean_dev) ** 3 for d in dev) / (n_d * std ** 3)
    return min(abs(skew), 5.0)


NFEAT = 6

W = [
    2.00,   # local residual run score (primary detector)
    1.80,   # direct deviation run score
    1.20,   # max local excess
    1.50,   # step jump
    1.00,   # periodic dip
    0.40,   # skewness
]


def _extract_features(times, mags, errs):
    n = len(mags)
    if n < 4:
        return [0.0] * NFEAT

    mad = _mad(mags)
    if mad < 1e-9:
        med_errs = [_safe_float(e) for e in errs]
        med_err = _median(med_errs)
        mad = max(0.02, med_err) if med_err > 0 else 0.05

    return [
        _local_residual_score(times, mags, mad, n),
        _direct_deviation_run_score(times, mags, mad, n),
        _max_local_excess(times, mags, mad, n),
        _step_jump_score(times, mags, mad, n),
        _periodic_dip_score(times, mags, mad, n),
        _skew_excess(times, mags, mad, n),
    ]


def _score_curve(feats):
    s = 0.0
    for i in range(NFEAT):
        v = feats[i]
        if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
            v = 0.0
        s += W[i] * max(0.0, v)
    return s


def rank(train_curves, test_curves):
    try:
        # Compute scores for training curves to understand clean distribution
        train_scores = []
        for c in train_curves:
            times, mags, errs = c
            feats = _extract_features(times, mags, errs)
            train_scores.append(_score_curve(feats))

        ts_sorted = sorted(train_scores)
        n_tr = len(ts_sorted)
        # Clean top 1% score as reference ceiling for natural variability
        clean_thresh = _quantile(ts_sorted, 0.99) if n_tr > 2 else 0.0

        test_scores = []
        for c in test_curves:
            times, mags, errs = c
            feats = _extract_features(times, mags, errs)
            s = _score_curve(feats)
            # Amplify scores above clean threshold (likely planted anomaly)
            if s > clean_thresh:
                excess = s - clean_thresh
                s += 1.5 * math.log1p(excess / max(clean_thresh, 0.5))
            test_scores.append(s)

        order = sorted(range(len(test_curves)), key=lambda i: (-test_scores[i], i))
        return order
    except Exception:
        return list(range(len(test_curves)))
