import math
import statistics


def rank(train_curves, test_curves):
    n = len(test_curves)
    
    # Compute features for all curves
    train_features = [_compute_features(c) for c in train_curves]
    test_features = [_compute_features(c) for c in test_curves]
    
    # Score each test curve - higher score = more RRc-like
    scores = []
    for i, feat in enumerate(test_features):
        score = _rrc_score(feat)
        scores.append((score, i))
    
    # Sort descending by score (most RRc first)
    scores.sort(key=lambda x: (-x[0], x[1]))
    
    return [idx for _, idx in scores]


def _compute_features(curve):
    """Extract discriminative features from a light curve."""
    times, mags, errs = curve
    n = len(mags)
    
    if n < 3:
        return {'kurtosis': 3.0, 'std': 1.0, 'skew': 0.0, 'mad': 1.0, 
                'iqr_range_ratio': 1.0}
    
    mean_mag = statistics.mean(mags)
    std = statistics.stdev(mags) if n > 1 else 1.0
    
    if std < 1e-10:
        return {'kurtosis': 3.0, 'std': 1e-10, 'skew': 0.0, 'mad': 1e-10,
                'iqr_range_ratio': 1.0}
    
    # Excess kurtosis (Fisher definition)
    m4 = sum((m - mean_mag)**4 for m in mags) / n
    excess_kurtosis = m4 / (std**4) - 3.0
    
    # Skewness
    m3 = sum((m - mean_mag)**3 for m in mags) / n
    skew = m3 / (std**3)
    
    # MAD (robust spread)
    median_mag = statistics.median(mags)
    mad = statistics.median([abs(m - median_mag) for m in mags])
    
    # IQR to full range ratio - captures distribution shape
    # For sinusoidal: more uniform -> higher ratio
    # For sawtooth: concentrated at ends -> lower ratio
    sorted_mags = sorted(mags)
    q1 = sorted_mags[n // 4]
    q3 = sorted_mags[3 * n // 4]
    iqr = q3 - q1
    
    p5 = sorted_mags[max(0, n // 20)]
    p95 = sorted_mags[min(n - 1, 19 * n // 20)]
    full_range = p95 - p5
    
    iqr_range_ratio = iqr / (full_range + 1e-10) if full_range > 0 else 1.0
    
    return {
        'kurtosis': excess_kurtosis,
        'std': std,
        'skew': skew,
        'mad': mad,
        'iqr_range_ratio': iqr_range_ratio
    }


def _rrc_score(feat):
    """Score indicating RRc-likeness. Higher = more likely RRc.
    
    Key discriminators:
    - Kurtosis: RRc ~1.79, RRab ~2.30 (LOWER excess kurtosis = more RRc) [strongest]
    - std: RRc ~0.15, RRab ~0.23 (LOWER = more RRc)
    - skew: RRc ~-0.01, RRab ~-0.55 (less negative = more RRc)
    
    New feature: iqr_range_ratio captures distribution shape differences
    """
    # Primary: kurtosis (most discriminative single feature)
    kurt_score = -feat['kurtosis']
    
    # Secondary: std (RRc has smaller amplitude)
    std_score = -feat['std']
    
    # Tertiary: skew (RRc closer to 0, RRab more negative)
    skew_score = feat['skew']
    
    # MAD as robust alternative to std
    mad_score = -feat['mad']
    
    # IQR range ratio: higher for more Gaussian-like distributions (RRc)
    iqr_score = feat['iqr_range_ratio']
    
    # Weighted combination with new shape feature
    score = (
        2.6 * kurt_score +           # Primary discriminator
        2.0 * std_score +            # Amplitude  
        1.9 * skew_score +           # Asymmetry
        1.4 * mad_score +            # Robust amplitude
        1.2 * iqr_score              # Distribution shape
    )
    
    return score
