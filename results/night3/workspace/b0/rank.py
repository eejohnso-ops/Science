import math
import statistics


def _std(vals):
    n = len(vals)
    if n < 2:
        return 0.0
    m = sum(vals) / n
    s = 0.0
    for v in vals:
        d = v - m
        s += d * d
    return math.sqrt(s / (n - 1))


def _mad(vals):
    if not vals:
        return 0.0
    med = statistics.median(vals)
    devs = [abs(v - med) for v in vals]
    return statistics.median(devs) * 1.4826


def _skew(vals):
    n = len(vals)
    if n < 3:
        return 0.0
    m = sum(vals) / n
    s = 0.0
    c = 0.0
    for v in vals:
        d = v - m
        s += d * d
        c += d * d * d
    if s <= 1e-12:
        return 0.0
    sd = math.sqrt(s / (n - 1))
    if sd <= 1e-12:
        return 0.0
    # sample skewness
    return (c / n) / (sd ** 3) * (n * (n - 1)) ** 0.5 / (n - 2) if n > 2 else 0.0


def _kurtosis(vals):
    n = len(vals)
    if n < 4:
        return 0.0
    m = sum(vals) / n
    s = 0.0
    q = 0.0
    for v in vals:
        d = v - m
        s += d * d
        q += d * d * d * d
    if s <= 1e-12:
        return 0.0
    sd = math.sqrt(s / (n - 1))
    if sd <= 1e-12:
        return 0.0
    # excess kurtosis (sample)
    m4 = q / n
    var = s / n
    if var <= 1e-12:
        return 0.0
    g2 = m4 / (var * var) - 3.0
    # adjust for sample bias roughly
    adj = ((n - 1) / ((n - 2) * (n - 3))) * ((n + 1) * g2 + 6.0) if n > 3 else g2
    return adj


def _lag_mad(vals):
    n = len(vals)
    if n < 2:
        return 0.0
    diffs = [abs(vals[i + 1] - vals[i]) for i in range(n - 1)]
    return statistics.median(diffs) * 1.4826


def _histogram_shape_stats(times, mags):
    """
    Compute shape descriptors from the magnitude distribution.
    RRc (first overtone): nearly sinusoidal -> lower skew, kurtosis near -1 to 0,
    amplitude smaller relative to spread.
    RRab (fundamental): sawtooth/asymmetric -> higher |skew|, more peaked tails.

    We also compute the fraction of mass in bins vs a Gaussian expectation.
    """
    n = len(mags)
    if n < 4:
        return (0.0, 0.0, 0.0, 0.0)

    mmed = statistics.median(mags)
    sdev = _std(mags)
    madv = _mad(mags)
    skw = _skew(mags)
    kur = _kurtosis(mags)

    # normalized robust spread ratio: RRc tends to have std/mad closer to gaussian ~1.0
    if madv > 1e-9:
        spread_ratio = sdev / madv
    else:
        spread_ratio = 1.0

    return (skw, kur, spread_ratio, madv)


def _fold_alias_stats(times, mags):
    """
    Given the aliasing problem, use phase folding over a grid of periods in [0.2, 0.7]
    and measure scatter reduction vs raw std. A more coherent (sinusoidal) light curve
    yields better fold coherence for sinusoid-shaped templates.

    We evaluate several trial periods and pick the best "coherence" score which is
    proportional to how much folding reduces variance when fitting a low-order
    harmonic model implicitly via binning.
    """
    n = len(mags)
    if n < 6:
        return (0.0, 0.0)

    raw_std = _std(mags)
    if raw_std <= 1e-9:
        return (0.0, 0.0)

    tmin = times[0]
    tmax = times[-1]
    span = tmax - tmin
    if span <= 1e-6:
        return (0.0, 0.0)

    best_coherence = -1.0
    best_period = 0.45

    # Grid of trial periods
    p_start = 0.20
    p_end = 0.70
    steps = 60
    for k in range(steps):
        P = p_start + (p_end - p_start) * (k + 0.5) / steps

        # Bin phases into nbins and compute variance of bin means weighted by counts
        nbins = max(6, min(12, n // 3))
        binsum = [0.0] * nbins
        bincnt = [0.0] * nbins
        for t, m in zip(times, mags):
            ph = ((t - tmin) % P) / P
            b = int(ph * nbins) % nbins
            binsum[b] += m
            bincnt[b] += 1.0

        # Weighted mean of bin means and variance among bin means
        total_cnt = sum(bincnt)
        if total_cnt <= 1e-9:
            continue
        grand = 0.0
        for i in range(nbins):
            if bincnt[i] > 0:
                grand += binsum[i] / bincnt[i] * bincnt[i]
        grand /= total_cnt

        bin_var = 0.0
        wsum = 0.0
        for i in range(nbins):
            if bincnt[i] > 1:
                mu = binsum[i] / bincnt[i]
                d = mu - grand
                # weight by sqrt(count) to favor well-populated bins
                w = math.sqrt(bincnt[i])
                bin_var += w * d * d
                wsum += w
        if wsum <= 1e-9:
            continue
        folded_std = math.sqrt(bin_var / wsum)
        coherence = raw_std / (folded_std + 1e-9)
        if coherence > best_coherence:
            best_coherence = coherence
            best_period = P

    # A sinusoidal-like curve should have good fold coherence with a single period
    return (best_coherence, best_period)


def _curve_stats(times, mags):
    """
    Return feature tuple used for scoring RRc-likeness.
    Higher score => more likely first overtone (RRc).
    """
    n = len(mags)
    if n < 3:
        return (0.0,)

    skw, kur, spread_ratio, madv = _histogram_shape_stats(times, mags)
    coh, per = _fold_alias_stats(times, mags)

    std_mag = _std(mags)
    lmad = _lag_mad(mags)

    # Features that favor RRc:
    #   low |skew|, kurtosis closer to 0 (not too peaked/heavy), smaller amplitude,
    #   good fold coherence, std/mad near gaussian.
    # Build a composite score.

    abs_skew = abs(skw)
    # Kurtosis target ~ -1..0 for sinusoid-ish; sawtooth tends more positive/negative? We'll use closeness to 0 as mildly better, but primarily rely on skew and amplitude.
    kur_score = -abs(kur)

    # Smaller std favors RRc (smaller amplitude), but must normalize against noise.
    amp_score = -std_mag

    # spread_ratio near 1.067 for gaussian (std/mad*?) Actually mad*1.4826 ~ std for normal, so ratio ~1. Favor closeness to 1.
    sr_score = -abs(spread_ratio - 1.0)

    # Higher fold coherence favors coherent single-mode; both are periodic but RRc more sinusoidal may fold cleaner? Not sure; use mildly positive.
    coh_score = coh * 0.5

    # Low lag-mad relative to std indicates smooth (sinusoidal) rather than sawtooth jumps.
    if std_mag > 1e-9:
        smoothness = lmad / std_mag
    else:
        smoothness = 1.0
    smooth_score = -smoothness

    score = (-0.35 * abs_skew) + (0.25 * kur_score) + (0.30 * amp_score) + \
            (0.20 * sr_score) + (0.15 * coh_score) + (0.25 * smooth_score)

    return (score, std_mag, abs_skew, kur, spread_ratio, coh, smoothness, per)


def rank(train_curves, test_curves):
    """
    Return a permutation of indices 0..len(test_curves)-1 ordering curves
    most-first-overtone (RRc)-like first.
    """
    n_test = len(test_curves)

    # Compute features for all curves in the same pool for consistent scaling.
    all_feats = []
    combined = list(train_curves) + list(test_curves)
    n_all = len(combined)

    raw_scores = []
    for (times, mags, errs) in combined:
        feats = _curve_stats(times, mags)
        raw_scores.append(feats[0])

    # Robust standardization of scores across the pool
    vals = raw_scores[:]
    med = statistics.median(vals) if vals else 0.0
    madv = _mad(vals) if vals else 1.0
    if madv <= 1e-9:
        madv = 1.0

    zscores = [(s - med) / madv for s in raw_scores]

    # The RRc portion is the higher end of RRc-likeness score.
    test_scores = zscores[n_all - n_test:] if n_all >= n_test else zscores[:n_test]

    order = sorted(range(n_test), key=lambda i: -test_scores[i])
    return order
