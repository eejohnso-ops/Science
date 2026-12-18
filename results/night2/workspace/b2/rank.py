import math
import statistics as st


def _robust_scale(vals):
    if not vals:
        return 1e-9
    med = st.median(vals)
    devs = [abs(v - med) for v in vals]
    mad = st.median(devs)
    return max(mad * 1.4826, 1e-6)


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


def _box_stats(res, scale):
    n = len(res)
    if n < 4 or scale <= 0:
        return {"maxz": 0.0, "sumpos": 0.0, "minz": 0.0, "sumneg": 0.0}
    z = [r / scale for r in res]
    maxz = max(z)
    minz = min(z)
    pos_sum = 0.0
    neg_sum = 0.0
    cnt_pos = 0
    cnt_neg = 0
    # count points above/below 2 sigma
    for v in z:
        if v > 1.5:
            pos_sum += v
            cnt_pos += 1
        elif v < -1.5:
            neg_sum += abs(v)
            cnt_neg += 1
    return {
        "maxz": maxz,
        "minz": minz,
        "sumpos": pos_sum / (cnt_pos if cnt_pos > 0 else 1),
        "sumneg": neg_sum / (cnt_neg if cnt_neg > 0 else 1),
    }


def _flare_score(t, y, scale):
    """Fast rise then exponential decay brightening."""
    n = len(y)
    if n < 5:
        return 0.0
    # Find local minima (brightest point in a flare since mag lower is brighter)
    best_score = 0.0
    for i in range(1, n - 2):
        if y[i] < y[i - 1] and y[i] <= y[i + 1]:
            # potential peak brightness (low mag)
            rise_start = i - 1
            decay_end = i + 1
            while decay_end < n and y[decay_end] > y[i]:
                decay_end += 1
            span_idx = decay_end - max(0, rise_start - 2)
            if span_idx >= 3:
                amp = st.median(y[max(0, i-5):i]) - y[i]
                if amp > 0.5 * scale:
                    # check fast rise and slow decay
                    left_pts = y[max(0, i-3):i]
                    right_pts = y[i+1:min(n, i+6)]
                    if left_pts and right_pts:
                        rise_rate = (st.median(left_pts) - y[i]) / max(1e-9, t[i]-t[max(0,i-len(left_pts))])
                        decay_rate = abs(st.median(right_pts) - y[i]) / max(1e-9, t[min(n-1,i+len(right_pts))]-t[i])
                        if rise_rate > 0 and decay_rate > 0:
                            asym = (rise_rate + 0.1) / (decay_rate + 0.1)
                            score = amp * min(asym, 5.0) / scale
                            best_score = max(best_score, score)
    return best_score


def _transit_score(t, y, scale):
    """Box-shaped dimming lasting < ~2 days."""
    n = len(y)
    if n < 6:
        return 0.0
    # Look for contiguous runs of high mag (dimming)
    best_score = 0.0
    i = 0
    while i < n - 3:
        j = i + 1
        while j < n and y[j] > st.median(y):
            j += 1
        if j - i >= 2:
            window = y[i:j]
            base = st.median(y)
            depth = st.median(window) - base
            width_days = t[min(j, n-1)] - t[i]
            if depth > 0.5 * scale and width_days < 3.0:
                score = depth / scale
                best_score = max(best_score, score)
        i = j + 1
    return best_score


def _eclipse_score(t, y, scale):
    """Repeated box-shaped dimmings with period 2-12 days."""
    n = len(y)
    if n < 8:
        return 0.0
    # Try folding for periods in range
    span = t[-1] - t[0]
    if span < 4:
        return 0.0
    best_score = 0.0
    periods = [2 + k * 0.5 for k in range(21)]  # 2 to 12 days
    for p in periods:
        if p > span / 2:
            break
        # Fold data by period
        folded_mags = {}
        for i in range(n):
            phase = (t[i] - t[0]) % p
            bin_idx = int(phase / p * 10)
            if bin_idx not in folded_mags:
                folded_mags[bin_idx] = []
            folded_mags[bin_idx].append(y[i])
        # Compute median per phase bin and variance
        phase_medians = []
        counts = []
        for b in range(10):
            if b in folded_mags and len(folded_mags[b]) > 0:
                phase_medians.append(st.median(folded_mags[b]))
                counts.append(len(folded_mags[b]))
        if len(phase_medians) < 4:
            continue
        global_med = st.median(phase_medians)
        # Dip depth
        min_phase_mag = min(phase_medians)
        dip_depth = global_med - min_phase_mag
        if dip_depth > 0.5 * scale:
            score = dip_depth / scale
            best_score = max(best_score, score)
    return best_score


def _step_score(t, y, scale):
    """Permanent brightening jump (outburst onset)."""
    n = len(y)
    if n < 5:
        return 0.0
    # Find step change in median magnitude
    best_step = 0.0
    for k in range(2, n - 2):
        left_med = st.median(y[:k])
        right_med = st.median(y[k:])
        diff = left_med - right_med  # positive if brightening (jump down in mag)
        if abs(diff) > 0.5 * scale:
            best_step = max(best_step, abs(diff) / scale)
    return best_step


def _extract_features(curve):
    t, y, e = curve
    n = len(t)
    if n < 3:
        return [0.0] * 12

    med_err = st.median(e) if e else 0.05
    
    # Robust baseline scale using MAD of residuals from linear fit
    resid_lin = _linfit_resid(t, y)
    scale_lin = _robust_scale(resid_lin)
    
    # Also use MAD of raw mags
    med_y = st.median(y)
    devs = [abs(v - med_y) for v in y]
    scale_raw = max(st.median(devs) * 1.4826, 1e-6)
    
    # Use combined robust scale
    scale = min(scale_lin, scale_raw) if scale_lin < scale_raw else scale_raw
    
    # Box stats on residuals
    bs = _box_stats(resid_lin, scale)
    
    # Feature components
    f_maxz = max(0.0, bs["maxz"])
    f_minz = max(0.0, -bs["minz"])  # dimming outlier
    
    # Flare detection score (brightening anomaly: negative mag deviation)
    flare_s = _flare_score(t, y, scale)
    
    # Transit detection score (dimming anomaly: positive mag deviation)
    transit_s = _transit_score(t, y, scale)
    
    # Eclipse periodicity score
    eclipse_s = _eclipse_score(t, y, scale)
    
    # Step jump score
    step_s = _step_score(t, y, scale)
    
    # Additional global features
    max_dev_lin = max(abs(r) for r in resid_lin) if resid_lin else 0.0
    norm_max_dev = max_dev_lin / (scale + 1e-9)
    
    mad_raw = _robust_scale(y)
    scatter_ratio = scale / (med_err + 1e-9)
    
    # Range feature
    mag_range = max(y) - min(y) if y else 0.0
    norm_range = mag_range / (scale + 1e-9)
    
    # Kurtosis-like spike measure: fraction of points beyond 3 sigma robust
    cnt_3sig = sum(1 for r in resid_lin if abs(r) > 3 * scale)
    frac_3sig = cnt_3sig / n
    
    return [
        f_maxz,
        f_minz,
        flare_s,
        transit_s,
        eclipse_s,
        step_s,
        norm_max_dev,
        scatter_ratio,
        norm_range,
        frac_3sig,
        scale,
        med_err
    ]


def _logistic_score(features, weights, bias):
    z = bias
    for i, w in enumerate(weights):
        if i < len(features):
            z += w * features[i]
    return 1.0 / (1.0 + math.exp(-max(-500, min(500, z))))


def rank(train_curves, test_curves):
    # Extract features for training set to understand "clean" variability stats
    train_feats = []
    for c in train_curves:
        feats = _extract_features(c)
        train_feats.append(feats)
    
    if not train_feats:
        return list(range(len(test_curves)))
    
    # Compute global normalization stats from training (clean) features
    n_feats = len(train_feats[0])
    feat_means = [0.0] * n_feats
    feat_stds = [1.0] * n_feats
    
    for f in train_feats:
        for i in range(n_feats):
            feat_means[i] += f[i]
    
    for i in range(n_feats):
        feat_means[i] /= len(train_feats)
    
    # Compute stds
    sq_diffs = [[0.0] * n_feats for _ in train_feats]
    for idx, f in enumerate(train_feats):
        for i in range(n_feats):
            d = f[i] - feat_means[i]
            sq_diffs[idx][i] = d * d
    
    for i in range(n_feats):
        var = sum(sq_diffs[j][i] for j in range(len(train_feats))) / len(train_feats)
        feat_stds[i] = max(math.sqrt(var), 1e-9)
    
    # Normalize features
    def normalize(feats):
        return [(feats[i] - feat_means[i]) / feat_stds[i] for i in range(n_feats)]
    
    train_norm = [normalize(f) for f in train_feats]
    
    # We don't have labels, so we use unsupervised heuristics: 
    # Anomalies should have higher values in shape-specific features and max deviation.
    # Construct a heuristic score combining key anomaly indicators.
    
    test_features = []
    for c in test_curves:
        feats = _extract_features(c)
        test_features.append(feats)
    
    test_norm = [normalize(f) for f in test_features]
    
    # Heuristic weights based on domain knowledge:
    # Indices: 0:maxz(bright outlier), 1:minz(dim outlier), 2:flare, 3:transit, 
    # 4:eclipse, 5:step, 6:norm_max_dev, 7:scatter_ratio, 8:norm_range, 9:frac_3sig,
    # 10:scale, 11:med_err
    
    # Strong positive weights for anomaly shape scores and outliers
    weights = [
        0.5,   # maxz
        0.5,   # minz
        1.2,   # flare score
        1.2,   # transit score
        1.2,   # eclipse score
        1.2,   # step score
        0.8,   # norm max dev
        -0.2,  # scatter ratio (clean stars have high natural scatter relative to err? careful)
        0.3,   # norm range
        0.5,   # frac_3sig
        -0.1,  # scale itself is less useful alone
        -0.1   # med_err
    ]
    
    scores = []
    for i, fn in enumerate(test_norm):
        s = _logistic_score(fn, weights, 0.0)
        scores.append((s, i))
    
    # Sort by score descending (most anomalous first)
    scores.sort(key=lambda x: -x[0])
    
    return [idx for _, idx in scores]
