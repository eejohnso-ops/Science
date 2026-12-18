import math
import statistics as st


def _mad(vals):
    if not vals:
        return 0.0
    m = st.median(vals)
    d = [abs(v - m) for v in vals]
    return st.median(d) * 1.4826


def _linfit_resid(t, y):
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


def _robust_scale(res):
    if not res:
        return 1e-9
    mad = _mad(res)
    if mad < 1e-6:
        # fallback to std
        mu = sum(res) / len(res)
        var = sum((r - mu)**2 for r in res) / max(1, len(res)-1)
        return max(math.sqrt(var), 1e-9)
    return mad


def _max_abs_z(res, scale):
    if scale <= 0 or not res:
        return 0.0
    return max(abs(r / scale) for r in res)


def _std_mags(y):
    if len(y) < 2:
        return 0.0
    mu = sum(y) / len(y)
    var = sum((v - mu)**2 for v in y) / (len(y)-1)
    return math.sqrt(var)


def _skew_mags(y):
    n = len(y)
    if n < 3:
        return 0.0
    mu = sum(y) / n
    sd = _std_mags(y)
    if sd <= 1e-9:
        return 0.0
    s = 0.0
    for v in y:
        z = (v - mu) / sd
        s += z*z*z
    return s / n


def _range_mags(y):
    if not y:
        return 0.0
    return max(y) - min(y)


def _feature_transit(t, y, scale):
    """Box-shaped dimming lasting less than about 2 days."""
    n = len(y)
    if n < 4 or scale <= 1e-9:
        return 0.0
    
    best_score = 0.0
    # Sliding window of duration ~1-3 days to find deep dips
    # Since epochs are sparse, we look for contiguous blocks of high magnitude (dimming)
    
    i = 0
    while i < n:
        j = i + 1
        max_len = min(n - i, 10)
        for k in range(2, max_len + 1):
            if i + k > n:
                break
            window = y[i:i+k]
            time_width = t[i+k-1] - t[i]
            if time_width > 3.0: # Transit < ~2 days, allow slack
                continue
            
            base_med = st.median(y)
            win_med = st.median(window)
            depth = win_med - base_med
            
            if depth > 0.5 * scale:
                score = depth / scale
                if score > best_score:
                    best_score = score
        i += 1
        
    return _clip(best_score, 0.0, 10.0)


def _feature_eclipses(t, y, scale):
    """Repeated box-shaped dimmings with period 2-12 days."""
    n = len(y)
    if n < 6 or scale <= 1e-9:
        return 0.0
    
    span = t[-1] - t[0]
    if span < 4.0:
        return 0.0
        
    best_score = 0.0
    # Periods from 2 to 12 days
    p_start = 2.0
    p_end = 12.0
    
    # Discretize periods
    steps = 50
    for k in range(steps):
        p = p_start + (p_end - p_start) * k / (steps - 1)
        if p > span / 2:
            break
            
        # Fold data by period p
        num_bins = max(4, int(span / p) * 4)
        bins = [[] for _ in range(num_bins)]
        
        for i in range(n):
            phase = (t[i] - t[0]) % p
            bin_idx = int(phase / p * num_bins)
            if 0 <= bin_idx < num_bins:
                bins[bin_idx].append(y[i])
                
        # Calculate variance of bin medians as proxy for periodicity strength
        bin_meds = []
        valid_bins = 0
        for b in bins:
            if len(b) > 0:
                bin_meds.append(st.median(b))
                valid_bins += 1
                
        if valid_bins < 3:
            continue
            
        global_med = st.median(bin_meds)
        max_dev = 0.0
        for m in bin_meds:
            dev = abs(m - global_med)
            if dev > max_dev:
                max_dev = dev
                
        # Eclipse signature: distinct dip, so max_dev should be significant
        score = max_dev / scale
        
        # Penalize if period is too short/long relative to coverage?
        if score > best_score:
            best_score = score
            
    return _clip(best_score, 0.0, 10.0)


def _feature_flare(t, y, scale):
    """Fast rise then exponential decay brightening."""
    n = len(y)
    if n < 4 or scale <= 1e-9:
        return 0.0
    
    # Flare: Brightening (lower mag). Look for local minima in y with sharp recovery.
    best_score = 0.0
    
    for i in range(1, n - 1):
        if y[i] < y[i-1] and y[i] < y[i+1]: # Local minimum (brightest)
            # Estimate amplitude relative to surrounding baseline
            left_base = st.median(y[max(0, i-5):i]) if i > 2 else y[0]
            right_base = st.median(y[i+1:min(n, i+6)]) if n-i > 2 else y[-1]
            
            amp = (left_base + right_base) / 2.0 - y[i]
            
            if amp > 0.5 * scale:
                # Check sharpness: rate of change
                dt_left = t[i] - t[max(0, i-3)] if i >= 3 else 1.0
                dt_right = t[min(n-1, i+3)] - t[i] if n-i >= 3 else 1.0
                
                rise_rate = (left_base - y[i]) / max(dt_left, 1e-9)
                decay_rate = abs(right_base - y[i]) / max(dt_right, 1e-9)
                
                # Flares have fast rise, slower decay usually, but shape varies.
                # High amplitude and localized is key.
                score = amp / scale
                
                if score > best_score:
                    best_score = score
                    
    return _clip(best_score, 0.0, 10.0)


def _feature_step(t, y, scale):
    """Permanent brightening jump (outburst onset)."""
    n = len(y)
    if n < 4 or scale <= 1e-9:
        return 0.0
    
    # Step down in magnitude (brightening). Find cut point where median before > median after significantly.
    best_score = 0.0
    
    for k in range(2, n - 2):
        left_med = st.median(y[:k])
        right_med = st.median(y[k:])
        
        diff = left_med - right_med # Positive if brightening step
        
        if diff > 0.5 * scale:
            score = diff / scale
            if score > best_score:
                best_score = score
                
    return _clip(best_score, 0.0, 10.0)


def _clip(x, lo, hi):
    if x < lo:
        return lo
    if x > hi:
        return hi
    return x


def _extract_features(curve):
    t, y, e = curve
    n = len(t)
    
    if n == 0:
        return [0.0] * 8
        
    # Robust residual scale from linear detrend
    resid = _linfit_resid(t, y)
    scale = _robust_scale(resid)
    
    # Normalize errors to see how well they predict variability
    med_err = st.median(e) if e else 0.05
    
    f_max_z = _max_abs_z(resid, scale)
    f_std_y = _std_mags(y)
    f_skew_y = _skew_mags(y)
    f_range_y = _range_mags(y)
    
    # Shape features normalized by robust scale
    f_transit = _feature_transit(t, y, scale)
    f_eclipses = _feature_eclipses(t, y, scale)
    f_flare = _feature_flare(t, y, scale)
    f_step = _feature_step(t, y, scale)
    
    # Additional feature: MAD of raw magnitudes
    mad_y = _mad(y)
    
    return [
        f_max_z,      # 0: max |z| from linear detrend (normalized by robust scale)
        f_std_y,      # 1: std of mags
        f_skew_y,     # 2: skewness of mags
        f_range_y,    # 3: range of mags
        f_transit,    # 4: transit detector score
        f_eclipses,   # 5: eclipse detector score
        f_flare,      # 6: flare detector score
        f_step,       # 7: step detector score
        mad_y,        # 8: MAD of raw mags
    ]


def rank(train_curves, test_curves):
    """
    Rank test curves by likelihood of containing a planted anomaly.
    
    Strategy:
    1. Extract robust features from training data (clean) to estimate baseline variability distributions.
    2. Extract features from test data.
    3. Use a combination of statistical outliers and shape-specific detectors.
    4. Since we don't have labels, we rely on the fact that anomalies are "stronger" or "more structured"
       than natural noise for these specific shapes, often appearing as high values in normalized scores.
       
    The feedback indicates that simple stats like max|z| (v) and std (v) are decent baselines (~0.5-0.6).
    Shape detectors can add discriminative power if calibrated correctly.
    
    We will combine:
    - Normalized maximum deviation from a robust linear trend (captures outliers/spikes/steps).
    - Specific shape scores (transit, eclipse, flare, step) which are normalized by the curve's own variability scale.
    - These shape scores should be higher for anomalous curves than clean ones *if* the anomaly is distinct.
    
    Note: The feedback shows top false positives have high max|z| but lower MAD/Err ratio compared to planted?
    Planted mean max|z| = 98, Clean mean max|z| = 92. This is a weak signal alone.
    However, shape detectors might be stronger for specific anomaly types.
    
    We construct a composite score:
    Score = w1 * (MaxZ / MedianMaxZ_Train) + w2 * MaxShapeScore
    
    Actually, better to standardize features based on training distribution.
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
        
    # 3. Extract and normalize test features
    test_scores = []
    for idx, c in enumerate(test_curves):
        feats = _extract_features(c)
        norm_feats = [(feats[i] - feat_means[i]) / feat_stds[i] for i in range(n_feat)]
        
        # Composite Score:
        # Features:
        # 0: max_z (z-score of max deviation). High is good.
        # 1: std_y. High is ambiguous (variability vs anomaly).
        # 2: skew_y. Ambiguous.
        # 3: range_y. Ambiguous.
        # 4-7: Shape detectors. These are normalized by curve's own scale, so they represent "strength" of shape relative to noise.
        #      Clean curves should have low scores here if detectors are specific.
        
        # We prioritize the max_z and the shape detectors.
        # Let's use a simple weighted sum of z-scored features where we expect positive correlation with anomaly.
        
        w = [
            1.0,   # max_z
            0.2,   # std_y (weak signal)
            0.2,   # skew_y (weak signal)
            0.3,   # range_y (weak signal)
            1.5,   # transit
            1.5,   # eclipse
            1.5,   # flare
            1.5,   # step
            0.5,   # mad_y
        ]
        
        score = 0.0
        for i in range(n_feat):
            if i < len(w):
                score += w[i] * norm_feats[i]
                
        test_scores.append((score, idx))
        
    # Sort by score descending
    test_scores.sort(key=lambda x: -x[0])
    
    return [idx for _, idx in test_scores]
