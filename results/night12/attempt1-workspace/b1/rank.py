import math
import statistics


def rank(train_curves, test_curves):
    """Rank test curves most-first-overtone (RRc)-like first."""
    
    # Extract rich feature vectors from each curve
    train_feats = [extract_features(c) for c in train_curves]
    test_feats = [extract_features(c) for c in test_curves]
    
    # Build composite score using multiple discriminative features
    # RRc properties: sinusoidal (low skew), Gaussian-like (lower kurtosis than RRab),
    # smaller amplitude, more symmetric light curve
    
    scores = []
    n_test = len(test_feats)
    
    for i in range(n_test):
        f = test_feats[i]
        
        score = 0.0
        
        # --- Kurtosis: primary discriminator ---
        # RRc mean kurt ~1.754, RRab mean kurt ~2.265
        # Lower kurtosis -> more RRc-like (sinusoidal/Gaussian)
        # Use robust normalization based on train distribution
        kurts = sorted([tf['kurtosis'] for tf in train_feats])
        n_k = len(kurts)
        k_med = kurts[n_k // 2]
        k_q1 = kurts[n_k // 4]
        k_q3 = kurts[3 * n_k // 4]
        k_iqr = max(k_q3 - k_q1, 0.01)
        
        # How far below the median (in IQR units)? Higher = more RRc-like
        kurt_score = (k_med - f['kurtosis']) / k_iqr
        score += kurt_score * 3.0
        
        # --- Skewness: secondary discriminator ---
        # RRc mean skew ~-0.003, RRab mean skew ~-0.553
        # RRc is near zero skew; RRab is strongly negative
        skews = sorted([tf['skewness'] for tf in train_feats])
        s_med = skews[n_k // 2]
        s_q1 = skews[n_k // 4]
        s_q3 = skews[3 * n_k // 4]
        s_iqr = max(s_q3 - s_q1, 0.01)
        
        # Closer to zero skew -> more RRc-like
        skew_score = -abs(f['skewness']) / s_iqr
        score += skew_score * 2.0
        
        # --- Standard deviation (amplitude proxy) ---
        # RRc mean std ~0.155, RRab mean std ~0.233
        # Lower std -> more RRc-like
        stds = sorted([tf['std'] for tf in train_feats])
        st_med = stds[n_k // 2]
        st_q1 = stds[n_k // 4]
        st_q3 = stds[3 * n_k // 4]
        st_iqr = max(st_q3 - st_q1, 0.005)
        
        std_score = (st_med - f['std']) / st_iqr
        score += std_score * 2.0
        
        # --- Lag-MAD: temporal variability ---
        # RRc mean lag-mad ~0.202, RRab mean ~0.234
        # Lower lag-mad -> more RRc-like (smoother)
        lads = sorted([tf['lag_mad'] for tf in train_feats])
        la_med = lads[n_k // 2]
        la_q1 = lads[n_k // 4]
        la_q3 = lads[3 * n_k // 4]
        la_iqr = max(la_q3 - la_q1, 0.005)
        
        lad_score = (la_med - f['lag_mad']) / la_iqr
        score += lad_score * 1.5
        
        # --- Additional shape features ---
        
        # Bimodality coefficient: sinusoidal has different peak structure
        # than sawtooth. Use kurtosis + skewness combination
        bc = (f['skewness']**2 + 1) / max(f['kurtosis'], 0.1)
        score -= bc * 0.5
        
        # Rise/fall asymmetry: RRab has fast rise, slow fall
        # Measure difference between brightening and fading rates
        score -= f.get('rise_fall_asym', 0) * 2.0
        
        # Fraction of time near max vs min brightness
        # RRc spends more time symmetrically distributed
        score += f.get('symmetry_score', 0) * 1.0
        
        scores.append((score, i))
    
    # Sort descending by score (highest RRc likelihood first)
    scores.sort(key=lambda x: -x[0])
    
    return [idx for _, idx in scores]


def extract_features(curve):
    """Extract discriminative features from a light curve."""
    times, mags, errs = curve
    n = len(times)
    
    if n < 5:
        return {
            'n': n, 'std': 0, 'skewness': 0, 'kurtosis': 0,
            'lag_mad': 0, 'rise_fall_asym': 0, 'symmetry_score': 0
        }
    
    mean_mag = statistics.mean(mags)
    std_val = statistics.stdev(mags) if n > 1 else 0.001
    
    # Skewness
    if std_val > 1e-8:
        skew = sum((m - mean_mag)**3 for m in mags) / (n * std_val**3)
        kurt = sum((m - mean_mag)**4 for m in mags) / (n * std_val**4) - 3.0
    else:
        skew = 0.0
        kurt = 0.0
    
    # Lag-MAD: median absolute difference between consecutive magnitudes
    diffs = [abs(mags[i+1] - mags[i]) for i in range(n-1)]
    lag_mad = statistics.median(diffs) if diffs else 0.001
    
    # Rise/fall asymmetry
    # Sort by time, find rising vs falling segments
    sorted_indices = sorted(range(n), key=lambda i: times[i])
    sorted_mags = [mags[i] for i in sorted_indices]
    
    mid = n // 2
    first_half_mean = statistics.mean(sorted_mags[:mid]) if mid > 0 else mean_mag
    second_half_mean = statistics.mean(sorted_mags[mid:]) if mid < n else mean_mag
    
    rise_fall_asym = second_half_mean - first_half_mean
    
    # Symmetry score: how symmetric is the magnitude distribution around median?
    med_mag = statistics.median(mags)
    above = [m for m in mags if m >= med_mag]
    below = [m for m in mags if m < med_mag]
    
    symmetry_score = 0.0
    if len(above) > 0 and len(below) > 0:
        above_mean = statistics.mean(above) - med_mag
        below_mean = med_mag - statistics.mean(below)
        # More symmetric = higher score
        symmetry_score = 1.0 - abs(above_mean - below_mean) / max(std_val, 0.001)
    
    return {
        'n': n,
        'std': std_val,
        'skewness': skew,
        'kurtosis': kurt,
        'lag_mad': lag_mad,
        'rise_fall_asym': rise_fall_asym,
        'symmetry_score': symmetry_score
    }
