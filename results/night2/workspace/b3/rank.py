import math
import statistics as st


def _robust_scale(vals):
    """Robust scale estimate (MAD)."""
    if not vals:
        return 1e-9
    med = st.median(vals)
    devs = [abs(v - med) for v in vals]
    mad = st.median(devs)
    # Scale MAD to std dev equivalent, ensure minimum floor
    return max(mad * 1.4826, 1e-9)


def _linfit_resid(t, y):
    """Linear detrend residuals."""
    n = len(y)
    if n < 3:
        return [0.0] * n
    mt = sum(t) / n
    my = sum(y) / n
    sxx = 0.0
    sxy = 0.0
    for i in range(n):
        dt = t[i] - mt
        sxx += dt * dt
        sxy += dt * (y[i] - my)
    if sxx <= 1e-9:
        return [y[i] - my for i in range(n)]
    slope = sxy / sxx
    intercept = my - slope * mt
    return [y[i] - (slope * t[i] + intercept) for i in range(n)]


def _feature_max_z(t, y):
    """Max absolute deviation from linear trend, normalized by robust scale."""
    if len(y) < 4:
        return 0.0
    resid = _linfit_resid(t, y)
    scale = _robust_scale(resid)
    max_dev = max(abs(r) for r in resid)
    return max_dev / scale


def _feature_range_mad(t, y):
    """Range of magnitudes divided by MAD (captures large spread relative to noise)."""
    if len(y) < 4:
        return 0.0
    rg = max(y) - min(y)
    mad = st.median([abs(v - st.median(y)) for v in y]) * 1.4826
    if mad <= 1e-9:
        mad = 1e-9
    return rg / mad


def _feature_std_mad(t, y):
    """Std dev divided by MAD (captures non-Gaussian tails/outliers)."""
    if len(y) < 4:
        return 0.0
    mu = sum(y) / len(y)
    var = sum((v - mu)**2 for v in y) / (len(y)-1)
    std = math.sqrt(var)
    mad = st.median([abs(v - mu) for v in y]) * 1.4826
    if mad <= 1e-9:
        mad = 1e-9
    return std / mad


def _feature_skew_abs(t, y):
    """Absolute skewness."""
    n = len(y)
    if n < 4:
        return 0.0
    mu = sum(y) / n
    var = sum((v - mu)**2 for v in y) / (n-1)
    sd = math.sqrt(var)
    if sd <= 1e-9:
        return 0.0
    s = 0.0
    for v in y:
        z = (v - mu) / sd
        s += z*z*z
    return abs(s / n)


def _feature_outlier_frac(t, y):
    """Fraction of points > 3 sigma from median."""
    n = len(y)
    if n < 8:
        return 0.0
    med = st.median(y)
    mad = st.median([abs(v - med) for v in y]) * 1.4826
    if mad <= 1e-9:
        return 0.0
    thr = 3.0 * mad
    cnt = sum(1 for v in y if abs(v - med) > thr)
    return cnt / n


def _feature_p2p_norm(t, y):
    """Max point-to-point jump normalized by median err (if available) or MAD."""
    if len(y) < 3:
        return 0.0
    max_jump = 0.0
    for i in range(1, len(y)):
        d = abs(y[i] - y[i-1])
        if d > max_jump:
            max_jump = d
    mad = st.median([abs(v - st.median(y)) for v in y]) * 1.4826
    if mad <= 1e-9:
        mad = 1e-9
    return max_jump / mad


def _feature_autocorr(t, y):
    """Autocorrelation at lag 1. Low/negative suggests spikes/anomalies vs smooth wander."""
    n = len(y)
    if n < 8:
        return 0.0
    mu = sum(y) / n
    var = sum((v - mu)**2 for v in y)
    if var <= 1e-9:
        return 0.0
    num = 0.0
    for i in range(1, n):
        num += (y[i] - mu) * (y[i-1] - mu)
    # Normalized autocorr roughly in [-1, 1]
    # We want to flag anomalies which might break smoothness, so we use absolute deviation from 0 or low value?
    # Actually, for AP ranking, often high variance/anomaly correlates with lower autocorrelation.
    # Let's return the negative autocorr as a "disorder" score.
    ac = num / var
    return -ac


def _extract_features(curve):
    t, y, e = curve
    
    # Core robust features
    f_max_z = _feature_max_z(t, y)
    f_range_mad = _feature_range_mad(t, y)
    f_std_mad = _feature_std_mad(t, y)
    f_skew_abs = _feature_skew_abs(t, y)
    f_outlier_frac = _feature_outlier_frac(t, y)
    f_p2p_norm = _feature_p2p_norm(t, y)
    f_autocorr = _feature_autocorr(t, y)
    
    # Simple features that were effective in naive stats
    med_err = st.median(e) if e else 0.05
    max_dev_err = 0.0
    if len(y) > 0 and med_err > 1e-9:
        resid = _linfit_resid(t, y)
        max_dev_err = max(abs(r) for r in resid) / med_err
        
    return [
        f_max_z,       # 0
        f_range_mad,   # 1
        f_std_mad,     # 2
        f_skew_abs,    # 3
        f_outlier_frac,# 4
        f_p2p_norm,    # 5
        f_autocorr,    # 6
        max_dev_err    # 7
    ]


def rank(train_curves, test_curves):
    """
    Rank curves by anomaly likelihood.
    
    Strategy:
    1. Extract robust features from training data (clean).
    2. Compute distribution statistics (mean/std) of these features on clean data.
    3. Normalize test features using clean stats.
    4. Combine normalized features into a score. Anomalies typically exhibit extreme values in
       deviation-based features (max_z, range_mad, outlier_frac).
       
    Based on previous feedback:
    - Naive max|z| and range were decent baselines.
    - False positives had high max|z| but lower MAD/Err ratio than planted? 
      Actually profile showed planted mean max|z|=98 vs clean=92, but top FP had 134 while top hits had 281.
      This suggests very high max|z| is good for finding real anomalies, but moderate high ones might be noise.
    - Using robust normalization (MAD) helps distinguish signal from natural variability.
    
    We will use a weighted sum of z-scored features where we expect positive correlation with anomaly presence.
    """
    
    # 1. Extract train features
    train_feats = []
    for c in train_curves:
        feats = _extract_features(c)
        train_feats.append(feats)
        
    if not train_feats:
        return list(range(len(test_curves)))
        
    n_feat = len(train_feats[0])
    
    # 2. Compute mean and std of features on training data (clean baseline)
    feat_means = [0.0] * n_feat
    for f in train_feats:
        for i, val in enumerate(f):
            feat_means[i] += val
            
    for i in range(n_feat):
        feat_means[i] /= len(train_feats)
        
    feat_stds = [1.0] * n_feat
    for f in train_feats:
        for i, val in enumerate(f):
            d = val - feat_means[i]
            feat_stds[i] += d*d
            
    for i in range(n_feat):
        var = feat_stds[i] / len(train_feats)
        feat_stds[i] = max(math.sqrt(var), 1e-9)
        
    # 3. Extract and normalize test features, then score
    test_scores = []
    
    # Weights based on expected discriminative power.
    # Max Z, Range/MAD, Outlier Frac are likely strong.
    # Autocorr (negative) helps break smoothness.
    weights = [
        1.0,   # max_z
        1.2,   # range_mad
        0.5,   # std_mad
        0.3,   # skew_abs
        1.5,   # outlier_frac
        0.8,   # p2p_norm
        0.2,   # autocorr (negative score = disorder)
        1.0    # max_dev_err
    ]
    
    for idx, c in enumerate(test_curves):
        feats = _extract_features(c)
        
        score = 0.0
        for i in range(n_feat):
            if i < len(weights):
                norm_val = (feats[i] - feat_means[i]) / feat_stds[i]
                # Clamp extreme outliers to avoid single feature dominating too much? 
                # Or let them dominate since they are strong signals.
                score += weights[i] * norm_val
                
        test_scores.append((score, idx))
        
    # Sort by score descending (most anomalous first)
    test_scores.sort(key=lambda x: -x[0])
    
    return [idx for _, idx in test_scores]
