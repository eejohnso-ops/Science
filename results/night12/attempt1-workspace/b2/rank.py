import math
import statistics
from collections import defaultdict


def _moments(vals):
    n = len(vals)
    if n < 2:
        return [0.0] * 6
    mu = sum(vals) / n
    m2 = sum((v - mu) ** 2 for v in vals) / n
    if m2 <= 1e-18:
        return [mu, 0.0, 0.0, 0.0, 0.0, 0.0]
    sd = math.sqrt(m2)
    z = [(v - mu) / sd for v in vals]
    m3 = sum(t ** 3 for t in z) / n
    m4 = sum(t ** 4 for t in z) / n
    m5 = sum(t ** 5 for t in z) / n
    m6 = sum(t ** 6 for t in z) / n
    return [mu, sd, m3, m4, m5, m6]


def _phase_dispersion(vals, times):
    """Compute a measure of phase coverage uniformity using time differences."""
    n = len(times)
    if n < 3:
        return 0.0
    diffs = [times[i + 1] - times[i] for i in range(n - 1)]
    mean_gap = sum(diffs) / len(diffs)
    if mean_gap < 1e-12:
        return 0.0
    var_gap = sum((d - mean_gap) ** 2 for d in diffs) / (len(diffs) - 1)
    return math.sqrt(var_gap) / mean_gap


def _folded_spread(mags, times, trial_period):
    """For a given trial period, fold and compute spread of magnitudes."""
    if trial_period < 0.05:
        return float('inf')
    phase_bins = defaultdict(list)
    nbins = max(4, int(math.ceil(2.0 * math.pi / (trial_period * 0.3))))
    for t, m in zip(times, mags):
        phase = (t % trial_period) / trial_period
        b = int(phase * nbins)
        if b >= nbins:
            b = nbins - 1
        phase_bins[b].append(m)
    
    # Compute variance within bins vs between bins
    all_mags = mags
    n = len(all_mags)
    mu = sum(all_mags) / n
    total_var = sum((m - mu) ** 2 for m in all_mags)
    if total_var < 1e-18:
        return float('inf')
    
    within_var = 0.0
    used_bins = 0
    for b, bmags in phase_bins.items():
        if len(bmags) >= 2:
            bm = sum(bmags) / len(bmags)
            within_var += sum((m - bm) ** 2 for m in bmags)
            used_bins += 1
    
    if used_bins == 0 or total_var < 1e-18:
        return float('inf')
    
    # Normalized: how much variance is explained by folding
    explained = 1.0 - (within_var / (total_var * n / max(1, sum(len(v) for v in phase_bins.values()))))
    return explained


def _compute_features(times, mags, errs):
    """Compute shape and distribution features from a light curve."""
    n = len(mags)
    if n < 5:
        return [0.0] * 24
    
    mu, sd, skew, kurt, m5, m6 = _moments(mags)
    
    # Amplitude measures
    sorted_mags = sorted(mags)
    amp = sorted_mags[-1] - sorted_mags[0]
    p10 = sorted_mags[max(0, int(0.1 * n))]
    p90 = sorted_mags[min(n - 1, int(0.9 * n))]
    robust_amp = p90 - p10
    
    # MAD (median absolute deviation)
    med = statistics.median(mags)
    mad_vals = [abs(m - med) for m in mags]
    mad = sorted(mad_vals)[n // 2]
    
    # Ratio of std to robust measures
    std_mad_ratio = sd / mad if mad > 1e-10 else 5.0
    
    # Percentile-based shape measures
    p25 = sorted_mags[max(0, int(0.25 * n))]
    p75 = sorted_mags[min(n - 1, int(0.75 * n))]
    iqr = p75 - p25
    
    # Bowley skewness (quantile-based)
    bowley_skew = (p75 + p25 - 2 * med) / iqr if iqr > 1e-10 else 0.0
    
    # Asymmetry of distribution around median
    below_med = [m for m in mags if m < med]
    above_med = [m for m in mags if m >= med]
    
    frac_below = len(below_med) / n if n > 0 else 0.5
    
    # Mean absolute deviation normalized by std
    mean_ad = sum(abs(m - mu) for m in mags) / n / sd if sd > 1e-10 else 0.0
    
    # Kurtosis-like measures from different perspectives
    # Tail heaviness: fraction beyond ±1.5 sigma
    tail_frac = sum(1 for m in mags if abs(m - mu) > 1.5 * sd) / n
    
    # Extreme tail: beyond ±2 sigma
    extreme_frac = sum(1 for m in mags if abs(m - mu) > 2.0 * sd) / n
    
    # Distribution entropy (binned)
    n_bins = min(8, max(4, n // 5))
    if amp > 1e-10:
        bins = [0] * n_bins
        for m in mags:
            b = int((m - sorted_mags[0]) / amp * n_bins)
            if b >= n_bins:
                b = n_bins - 1
            bins[b] += 1
        total = sum(bins)
        entropy = 0.0
        if total > 0:
            for c in bins:
                if c > 0:
                    p = c / total
                    entropy -= p * math.log(p)
    else:
        entropy = 0.0
    
    # Normalized entropy (max is log(n_bins))
    norm_entropy = entropy / math.log(n_bins) if n_bins > 1 and entropy > 0 else 0.0
    
    # Bimodality indicator using bins
    # For sinusoidal: U-shaped distribution (bimodal at extremes)
    # Count peaks in histogram
    peak_count = 0
    for i in range(1, n_bins - 1):
        if bins[i] > bins[i - 1] and bins[i] > bins[i + 1]:
            peak_count += 1
    # Also check edges
    if n_bins >= 2:
        if bins[0] > bins[1]:
            peak_count += 1
        if bins[-1] > bins[-2]:
            peak_count += 1
    
    # Error-weighted statistics
    avg_err = sum(errs) / n if errs else 0.0
    snr_proxy = sd / avg_err if avg_err > 1e-10 else 50.0
    
    # Photometric error correlation with magnitude
    err_mean = avg_err
    err_var = sum((e - err_mean) ** 2 for e in errs) / n if n > 1 else 0.0
    if err_var > 1e-18 and sd > 1e-18:
        mag_err_corr = sum((m - mu) * (e - err_mean) for m, e in zip(mags, errs)) / (sd * math.sqrt(err_var) * n)
    else:
        mag_err_corr = 0.0
    
    # Time-domain features (even with sparse sampling)
    time_spread = _phase_dispersion(times, times) if n > 2 else 0.0
    span = times[-1] - times[0] if n > 0 else 0.0
    
    # Autocorrelation at various lags (using magnitude differences)
    # With sparse sampling, adjacent points are at random phases
    # But we can look at distribution of consecutive differences
    diffs = [mags[i + 1] - mags[i] for i in range(n - 1)]
    diff_abs_mean = sum(abs(d) for d in diffs) / len(diffs) if diffs else 0.0
    diff_std = statistics.stdev(diffs) if len(diffs) > 1 else 0.0
    
    # Ratio of mean absolute difference to std (related to smoothness)
    smoothness_ratio = diff_abs_mean / sd if sd > 1e-10 else 0.0
    
    # Quartile asymmetry
    q3_q2 = p75 - med
    q2_q1 = med - p25
    quart_asym = (q3_q2 - q2_q1) / iqr if iqr > 1e-10 else 0.0
    
    # Range-normalized higher moments
    norm_skew = skew * (sd ** 3) / (amp ** 3) if amp > 1e-10 else 0.0
    
    # Combined shape indicator: kurtosis adjusted for amplitude
    # RRc should be more sinusoidal -> lower kurtosis, more symmetric
    shape_score = -kurt + abs(skew) * 0.5
    
    features = [
        sd, skew, kurt, m5, m6,
        amp, robust_amp, std_mad_ratio,
        bowley_skew, frac_below, mean_ad,
        tail_frac, extreme_frac, norm_entropy,
        peak_count, avg_err, snr_proxy, mag_err_corr,
        time_spread, span, diff_std, smoothness_ratio,
        quart_asym, shape_score
    ]
    
    return features


def _normalize_features(all_feats):
    """Z-score normalize features across all curves."""
    n_curves = len(all_feats)
    n_feat = len(all_feats[0]) if n_curves > 0 else 0
    
    means = [0.0] * n_feat
    stds = [1.0] * n_feat
    
    for j in range(n_feat):
        vals = [f[j] for f in all_feats]
        mu = sum(vals) / len(vals)
        var = sum((v - mu) ** 2 for v in vals) / max(1, len(vals) - 1)
        sd = math.sqrt(var) if var > 0 else 1.0
        if sd < 1e-10:
            sd = 1.0
        means[j] = mu
        stds[j] = sd
    
    return means, stds


def rank(train_curves, test_curves):
    """Rank test curves by likelihood of being RRc (first overtone)."""
    
    # Compute features for all curves
    train_feats = []
    for curve in train_curves:
        times, mags, errs = curve
        f = _compute_features(times, mags, errs)
        train_feats.append(f)
    
    test_feats_raw = []
    for i, curve in enumerate(test_curves):
        times, mags, errs = curve
        f = _compute_features(times, mags, errs)
        test_feats_raw.append((i, f))
    
    # Combine for normalization
    all_feats = train_feats + [f for _, f in test_feats_raw]
    feat_means, feat_stds = _normalize_features(all_feats)
    
    n_feat = len(feat_means)
    
    # Normalize test features
    test_norm = []
    for idx, f in test_feats_raw:
        nf = [(f[j] - feat_means[j]) / feat_stds[j] for j in range(n_feat)]
        test_norm.append((idx, nf))
    
    # Feature indices (0-based):
    # 0: sd, 1: skew, 2: kurt, 3: m5, 4: m6
    # 5: amp, 6: robust_amp, 7: std_mad_ratio
    # 8: bowley_skew, 9: frac_below, 10: mean_ad
    # 11: tail_frac, 12: extreme_frac, 13: norm_entropy
    # 14: peak_count, 15: avg_err, 16: snr_proxy, 17: mag_err_corr
    # 18: time_spread, 19: span, 20: diff_std, 21: smoothness_ratio
    # 22: quart_asym, 23: shape_score
    
    # Build composite RRc score
    # RRc characteristics (vs RRab):
    # - Smaller amplitude -> lower sd, amp
    # - More sinusoidal -> lower |skew|, different kurtosis pattern
    # - Distribution more Gaussian-like or arcsine-like
    # - Lower extreme_frac relative to expectation
    
    scores = []
    for idx, nf in test_norm:
        score = 0.0
        
        # Primary discriminators (negative weight = higher value means less RRc-like)
        # Lower amplitude -> more likely RRc
        score -= 1.5 * nf[0]   # std_mag
        score -= 1.0 * nf[5]   # amp
        score -= 0.8 * nf[6]   # robust_amp
        
        # Shape: skewness and kurtosis patterns
        # RRab sawtooth has specific asymmetry; RRc is more symmetric
        score -= 1.2 * abs(nf[1])  # |skew| - but need signed version too
        score += 0.5 * nf[1] if nf[1] < 0 else -0.5 * nf[1]  # directional skew
        
        # Kurtosis: sinusoidal has lower kurtosis than sawtooth
        score -= 1.8 * nf[2]   # kurtosis (lower = more RRc)
        
        # Higher moments
        score -= 0.6 * nf[3]   # m5
        
        # Distribution shape ratios
        score += 0.7 * nf[7]   # std/MAD ratio
        score -= 1.0 * nf[8]   # bowley_skew (related to asymmetry)
        
        # Tail behavior
        score -= 0.9 * nf[11]  # tail_frac
        score -= 0.7 * nf[12]  # extreme_frac
        
        # Entropy: more uniform distribution might indicate different mode
        score += 0.4 * nf[13]  # norm_entropy
        
        # Smoothness indicators
        score += 0.5 * nf[21]  # smoothness_ratio
        
        # Quartile asymmetry
        score -= 0.8 * nf[22]  # quart_asym
        
        # Combined shape score
        score -= 1.0 * nf[23]  # shape_score
        
        scores.append((idx, score))
    
    # Sort by score descending (highest = most RRc-like)
    scores.sort(key=lambda x: -x[1])
    
    return [idx for idx, _ in scores]
