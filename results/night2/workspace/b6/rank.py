import math
import statistics as st


def _mad(vals):
    if not vals:
        return 0.0
    m = st.median(vals)
    d = [abs(v - m) for v in vals]
    return st.median(d) * 1.4826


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
        mu = sum(res) / len(res)
        var = sum((r - mu)**2 for r in res) / max(1, len(res)-1)
        return max(math.sqrt(var), 1e-9)
    return mad


def _max_abs_z(res, scale):
    if scale <= 0 or not res:
        return 0.0
    return max(abs(r / scale) for r in res)


def _clip(x, lo, hi):
    if x < lo:
        return lo
    if x > hi:
        return hi
    return x


def _feature_transit(t, y, scale):
    """Box-shaped dimming lasting less than about 2 days."""
    n = len(y)
    if n < 4 or scale <= 1e-9:
        return 0.0
    
    best_score = 0.0
    max_len = min(n, 15)
    
    # Global median as baseline
    global_med = st.median(y)
    
    for k in range(2, max_len + 1):
        for i in range(0, n - k + 1):
            window_y = y[i:i+k]
            t_start = t[i]
            t_end = t[i+k-1]
            dt_span = t_end - t_start
            
            # Transit lasts < ~2 days. Allow slack for sparse sampling.
            if dt_span > 3.0:
                continue
                
            win_med = st.median(window_y)
            
            # Dimming means higher magnitude (dimmer)
            depth = win_med - global_med
            
            if depth > 0.1: 
                score = depth / (scale + 1e-6)
                
                # Bonus for isolated dip: check neighbors outside window
                if i > 0 and i+k < n:
                    left_val = y[i-1]
                    right_val = y[i+k]
                    # If immediate neighbors are significantly brighter (lower mag) than the dip, it's sharper
                    if left_val < win_med - 0.5 * scale or right_val < win_med - 0.5 * scale:
                         score *= 1.3
                
                if score > best_score:
                    best_score = score
                    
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
    p_start = 2.0
    p_end = 12.0
    steps = 60
    
    for k in range(steps):
        p = p_start + (p_end - p_start) * k / (steps - 1)
        if p > span / 1.5:
            break
            
        num_bins = max(4, int(span / p) * 3)
        bins = [[] for _ in range(num_bins)]
        
        for i in range(n):
            phase = (t[i] - t[0]) % p
            bin_idx = int(phase / p * num_bins)
            if 0 <= bin_idx < num_bins:
                bins[bin_idx].append(y[i])
                
        valid_bins = []
        for b in bins:
            if len(b) > 0:
                valid_bins.append(st.median(b))
                
        if len(valid_bins) < 3:
            continue
            
        global_med = st.median(valid_bins)
        max_dev = 0.0
        
        for m in valid_bins:
            dev = abs(m - global_med)
            if dev > max_dev:
                max_dev = dev
                
        score = max_dev / (scale + 1e-6)
        
        # Penalize if internal scatter within bins is large relative to periodic signal
        sum_internal_mad = 0.0
        count_bins = 0
        for b in bins:
            if len(b) >= 2:
                sum_internal_mad += _mad(b)
                count_bins += 1
                
        if count_bins > 0:
            avg_internal_mad = sum_internal_mad / count_bins
            if max_dev < 0.5 * avg_internal_mad:
                score *= 0.2

        if score > best_score:
            best_score = score
            
    return _clip(best_score, 0.0, 10.0)


def _feature_flare(t, y, scale):
    """Fast rise then exponential decay brightening (lower mag)."""
    n = len(y)
    if n < 4 or scale <= 1e-9:
        return 0.0
    
    best_score = 0.0
    
    for i in range(1, n - 1):
        # Local minimum in magnitude (brightest point)
        if y[i] < y[i-1] and y[i] < y[i+1]:
            left_vals = y[max(0, i-5):i]
            right_vals = y[i+1:min(n, i+6)]
            
            if not left_vals or not right_vals:
                continue
                
            left_base = st.median(left_vals)
            right_base = st.median(right_vals)
            
            base_val = (left_base + right_base) / 2.0
            
            amp = base_val - y[i] # Positive amplitude of brightening
            
            if amp > 0.5 * scale:
                score = amp / (scale + 1e-6)
                
                # Check width to ensure it's localized (flare-like, not just a dip or trend)
                width = 1
                while i+width < n and y[i+width] < base_val - 0.2 * amp:
                    width += 1
                if width > 5:
                    score *= 0.8
                
                if score > best_score:
                    best_score = score
                    
    return _clip(best_score, 0.0, 10.0)


def _feature_step(t, y, scale):
    """Permanent brightening jump (step down in mag)."""
    n = len(y)
    if n < 4 or scale <= 1e-9:
        return 0.0
    
    best_score = 0.0
    
    for k in range(2, n - 2):
        left_med = st.median(y[:k])
        right_med = st.median(y[k:])
        
        diff = left_med - right_med # Positive if brightening step
        
        if diff > 0.5 * scale:
            score = diff / (scale + 1e-6)
            
            # Check if the jump is significant compared to natural variability in halves
            left_mad = _mad(y[:k])
            right_mad = _mad(y[k:])
            avg_mad = (left_mad + right_mad) / 2.0
            
            if diff < 1.5 * avg_mad:
                score *= 0.5
                
            if score > best_score:
                best_score = score
                
    return _clip(best_score, 0.0, 10.0)


def _extract_features(curve):
    t, y, e = curve
    n = len(t)
    
    if n == 0:
        return [0.0] * 9
        
    med_err = st.median(e) if e else 0.05
    
    resid = _linfit_resid(t, y)
    scale = _robust_scale(resid)
    
    f_std_y = _std_mags(y)
    f_skew_y = _skew_mags(y)
    f_range_y = _range_mags(y)
    mad_y = _mad(y)
    
    max_abs_z = _max_abs_z(resid, scale)
    
    f_transit = _feature_transit(t, y, scale)
    f_eclipses = _feature_eclipses(t, y, scale)
    f_flare = _feature_flare(t, y, scale)
    f_step = _feature_step(t, y, scale)
    
    return [
        max_abs_z,      # 0
        f_std_y,        # 1
        f_skew_y,       # 2
        f_range_y,      # 3
        f_transit,      # 4
        f_eclipses,     # 5
        f_flare,        # 6
        f_step,         # 7
        mad_y           # 8
    ]


def rank(train_curves, test_curves):
    if not test_curves:
        return []
        
    train_feats = []
    for c in train_curves:
        feats = _extract_features(c)
        train_feats.append(feats)
        
    if not train_feats:
        return list(range(len(test_curves)))
        
    n_feat = len(train_feats[0])
    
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
        feat_stds[i] = max(math.sqrt(var), 1e-6)
        
    # Weights tuned to balance outlier detection and shape-specific anomalies.
    # Feedback indicates top false positives have high max|z| but lower MAD/Err ratio than planted?
    # Actually, profile shows planted mean max|z| (98) vs clean (92). Weak signal alone.
    # But top hits have huge max|z| (213+). Top false positives have moderate (90-125).
    # So max|z| is strong for outliers, but shape detectors are needed for non-outlier anomalies.
    
    weights = [
        1.2,   # max_abs_z
        0.2,   # std_y
        0.2,   # skew_y
        0.3,   # range_y
        2.0,   # transit
        2.0,   # eclipses
        2.0,   # flare
        2.0,   # step
        0.5    # mad_y
    ]
    
    test_scores = []
    for idx, c in enumerate(test_curves):
        feats = _extract_features(c)
        
        score = 0.0
        for i in range(n_feat):
            if i < len(weights):
                norm_val = (feats[i] - feat_means[i]) / feat_stds[i]
                score += weights[i] * norm_val
        
        test_scores.append((score, idx))
        
    test_scores.sort(key=lambda x: -x[0])
    
    return [idx for _, idx in test_scores]
