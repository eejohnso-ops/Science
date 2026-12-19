import math
from collections import defaultdict


def rank(train_curves, test_curves):
    """Rank curves most-RRc (first overtone)-like first using kurtosis-dominant blend."""

    def curve_stats(curve):
        times, mags, errs = curve
        n = len(mags)
        if n < 4:
            return None

        mean_m = sum(mags) / n
        var = sum((m - mean_m) ** 2 for m in mags) / n
        std = math.sqrt(var) if var > 0 else 1e-9

        # Skewness
        skew = sum(((m - mean_m) / std) ** 3 for m in mags) / n if std > 1e-9 else 0.0

        # Excess kurtosis (normal=0, but here values are ~1.5-2.3 due to sampling/shape)
        kurt = sum(((m - mean_m) / std) ** 4 for m in mags) / n - 3.0 if std > 1e-9 else 0.0

        # Lag-mad
        diffs = [abs(mags[i + 1] - mags[i]) for i in range(n - 1)]
        diffs.sort()
        lag_mad = diffs[len(diffs) // 2] if diffs else 0.0

        return {
            'std': std,
            'skew': skew,
            'kurt': kurt,
            'lag_mad': lag_mad,
            'n_epochs': n,
            'span': times[-1] - times[0] if n > 1 else 0.0,
        }

    train_feats = [curve_stats(c) for c in train_curves]
    test_feats = [curve_stats(c) for c in test_curves]

    # Filter out None
    valid_train = [f for f in train_feats if f is not None]
    valid_test_idx = [i for i, f in enumerate(test_feats) if f is not None]

    if not valid_train:
        return list(range(len(test_curves)))

    # Use robust normalization from training distribution
    kurt_vals = sorted(f['kurt'] for f in valid_train)
    std_vals = sorted(f['std'] for f in valid_train)
    skew_vals = sorted(abs(f['skew']) for f in valid_train)
    lag_vals = sorted(f['lag_mad'] for f in valid_train)

    n_tr = len(valid_train)

    def percentile(vals, q):
        idx = int(q * (n_tr - 1))
        return vals[idx]

    kurt_lo, kurt_hi = percentile(kurt_vals, 0.05), percentile(kurt_vals, 0.95)
    std_lo, std_hi = percentile(std_vals, 0.05), percentile(std_vals, 0.95)
    skew_med = percentile(skew_vals, 0.5)
    lag_lo, lag_hi = percentile(lag_vals, 0.05), percentile(lag_vals, 0.95)

    kurt_range = max(kurt_hi - kurt_lo, 1e-6)
    std_range = max(std_hi - std_lo, 1e-6)
    lag_range = max(lag_hi - lag_lo, 1e-6)

    def rrc_score(f):
        if f is None:
            return -999.0

        # Kurtosis is the strongest single discriminator (AP 0.878 with ^ direction).
        # RRc has LOWER kurtosis than RRab in this dataset's profile means? 
        # Wait: RRc mean kurt=1.754, RRab mean kurt=2.2649 -> RRc is lower.
        # So LOWER kurt = more RRc-like. Score should be HIGHER for lower kurt.
        
        kurt_norm = (f['kurt'] - kurt_lo) / kurt_range
        kurt_norm = max(0.0, min(1.0, kurt_norm))
        # Lower kurt -> higher score
        kurt_score = 1.0 - kurt_norm

        # Std: RRc mean std=0.1546, RRab mean std=0.2328 -> lower std = more RRc-like
        std_norm = (f['std'] - std_lo) / std_range
        std_norm = max(0.0, min(1.0, std_norm))
        std_score = 1.0 - std_norm

        # Skew: RRc mean skew=-0.0027, RRab mean skew=-0.5532 -> |skew| smaller for RRc
        abs_skew = abs(f['skew'])
        skew_score = 1.0 - min(abs_skew / max(skew_med * 2.0, 1e-6), 1.0)

        # Lag-mad: RRc mean=0.2017, RRab mean=0.2335 -> lower lag_mad = more RRc-like
        lag_norm = (f['lag_mad'] - lag_lo) / lag_range
        lag_norm = max(0.0, min(1.0, lag_norm))
        lag_score = 1.0 - lag_norm

        # Weighted blend: kurtosis dominates per feedback
        score = (0.55 * kurt_score +
                 0.20 * std_score +
                 0.15 * skew_score +
                 0.10 * lag_score)

        return score

    scored = [(rrc_score(f), i) for i, f in enumerate(test_feats)]
    scored.sort(key=lambda x: -x[0])

    result = [idx for _, idx in scored]
    return result
