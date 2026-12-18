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
    # Sliding window approach to find contiguous elevated magnitude (dimming) segments
    # that are short in time duration.
    
    i = 0
    while i < n:
        max_len = min(n - i, 15) # Limit segment length
        for k in range(2, max_len + 1):
            if i + k > n:
                break
            window = y[i:i+k]
            time_width = t[i+k-1] - t[i]
            
            # Transit duration constraint: < ~2 days. Allow some slack for sampling.
            if time_width > 3.0:
                continue
            
            base_med = st.median(y)
            win_med = st.median(window)
            depth = win_med - base_med
            
            if depth > 0.5 * scale:
                score = depth / scale
                # Penalize very short windows slightly less than long ones to favor boxiness?
                # Or just take max score.
                if score > best_score:
                    best_score = score
        i += 1
        
    return _clip(best_score, 0.0, 20.0)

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
        if p > span / 2:
            break
            
        num_bins = max(4, int(span / p) * 4)
        bins = [[] for _ in range(num_bins)]
        
        for i in range(n):
            phase = (t[i] - t[0]) % p
            bin_idx = int(phase / p * num_bins)
            if 0 <= bin_idx < num_bins:
                bins[bin_idx].append(y[i])
                
        bin_meds = []
        valid_bins = 0
        for b in bins:
            if len(b) > 0:
                bin_meds.append(st.median(b))
                valid_bins += 1
                
        if valid_bins < 3:
            continue
            
        global_med = st.median(bin_meds)
        
        # Calculate amplitude of variation in phase space
        max_dev = 0.0
        for m in bin_meds:
            dev = abs(m - global_med)
            if dev > max_dev:
                max_dev = dev
                
        score = max_dev / scale
        
        if score > best_score:
            best_score = score
            
    return _clip(best_score, 0.0, 20.0)

def _feature_flare(t, y, scale):
    """Fast rise then exponential decay brightening."""
    n = len(y)
    if n < 4 or scale <= 1e-9:
        return 0.0
    
    best_score = 0.0
    
    for i in range(1, n - 1):
        # Local minimum in magnitude (brightest point)
        if y[i] < y[i-1] and y[i] < y[i+1]:
            # Baseline estimation from neighbors
            left_base = st.median(y[max(0, i-5):i]) if i > 2 else y[0]
            right_base = st.median(y[i+1:min(n, i+6)]) if n-i > 2 else y[-1]
            
            amp = (left_base + right_base) / 2.0 - y[i]
            
            if amp > 0.5 * scale:
                score = amp / scale
                if score > best_score:
                    best_score = score
                    
    return _clip(best_score, 0.0, 20.0)

def _feature_step(t, y, scale):
    """Permanent brightening jump (outburst onset)."""
    n = len(y)
    if n < 4 or scale <= 1e-9:
        return 0.0
    
    best_score = 0.0
    
    for k in range(2, n - 2):
        left_med = st.median(y[:k])
        right_med = st.median(y[k:])
        
        diff = left_med - right_med # Positive if brightening step (mag decreases)
        
        if diff > 0.5 * scale:
            score = diff / scale
            if score > best_score:
                best_score = score
                    
    return _clip(best_score, 0.0, 20.0)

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
        return [0.0] * 9
        
    # Robust residual scale from linear detrend
    resid = _linfit_resid(t, y)
    scale = _robust_scale(resid)
    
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
    
    Strategy Refinement based on feedback:
    Previous attempt had high false positives in top 10 with moderate max|z|.
    Planted mean max|z| is higher than clean mean (98 vs 92), but variance is huge.
    Shape detectors are key. 
    
    The previous code used a weighted sum of normalized features.
    Let's adjust weights to favor shape detectors more strongly, as they are specific to the planted anomalies.
    Also, normalize training features using robust statistics (Median and MAD) rather than Mean/Std, 
    because natural variability can have outliers that skew mean/std.
    
    Features:
    0: max_z (outlier strength relative to own scatter)
    1-3, 8: General variability stats (std, skew, range, mad). These distinguish high-variance stars from low-variance ones.
       Planted anomalies are often planted on variable stars? Or just any star? 
       "train_curves ... real Gaia DR1 epoch photometry of variable-star candidates". 
       So baseline is variable. 
       Feedback: "top false positives have high max|z| but lower MAD/Err ratio compared to planted?"
       Actually, looking at profiles:
       Top 10 False: mad_mag 0.09, med_err 0.01, max|z| 134
       Top 10 Planted: mad_mag 0.10, med_err 0.01, max|z| 281
       
       The false positives have lower MAD (less natural variability) but high max|z|. 
       Wait, if they have low MAD, then a small deviation yields huge Z. 
       Clean stars with very low noise and a single glitch look like anomalies?
       
       To suppress these, we might need to penalize curves where the "anomaly" is just an outlier in a very quiet star, 
       OR ensure that the shape detectors are strong. A single glitch won't trigger Transit/Flare/Step/Eclipse detectors as strongly as a real shape.
       
       Therefore, increasing weight on Shape Detectors (4-7) should help suppress simple outliers.
    """
    
    # 1. Extract train features
    train_feats = []
    for c in train_curves:
        feats = _extract_features(c)
        train_feats.append(feats)
        
    if not train_feats:
        return list(range(len(test_curves)))
        
    n_feat = len(train_feats[0])
    
    # 2. Compute robust normalization stats (Median and MAD) for each feature on training data
    feat_meds = [0.0] * n_feat
    feat_mads = [1e-9] * n_feat
    
    for i in range(n_feat):
        col = [f[i] for f in train_feats]
        med = st.median(col)
        mad = _mad(col)
        if mad < 1e-6:
            # Fallback to std if MAD is too small (feature constant)
            mu = sum(col) / len(col)
            var = sum((c - mu)**2 for c in col) / max(1, len(col)-1)
            mad = max(math.sqrt(var), 1e-9)
        feat_meds[i] = med
        feat_mads[i] = mad
        
    # 3. Extract and normalize test features
    test_scores = []
    for idx, c in enumerate(test_curves):
        feats = _extract_features(c)
        
        # Normalize: (val - median_train) / mad_train
        norm_feats = []
        for i in range(n_feat):
            val = feats[i]
            z = (val - feat_meds[i]) / feat_mads[i]
            norm_feats.append(z)
            
        # Composite Score
        # We want to prioritize shape detectors. 
        # max_z is good but noisy. 
        # General variability stats (std, range, mad) are ambiguous but can help calibrate if an anomaly is small relative to natural noise?
        # No, we normalized by MAD of the feature distribution across TRAINING curves. 
        # So a high z-score in 'mad_y' means this star is more variable than average clean stars.
        
        w = [
            1.0,   # max_z
            0.2,   # std_y
            0.2,   # skew_y
            0.3,   # range_y
            2.5,   # transit (High weight for specific shape)
            2.5,   # eclipse (High weight)
            2.5,   # flare (High weight)
            2.5,   # step (High weight)
            0.3,   # mad_y
        ]
        
        score = 0.0
        for i in range(n_feat):
            if i < len(w):
                # Clip z-scores to prevent extreme values from dominating excessively
                z_val = norm_feats[i]
                if z_val > 10.0: z_val = 10.0
                elif z_val < -10.0: z_val = -10.0
                score += w[i] * z_val
                
        test_scores.append((score, idx))
        
    # Sort by score descending
    test_scores.sort(key=lambda x: -x[0])
    
    return [idx for _, idx in test_scores]
