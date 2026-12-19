import math
from collections import defaultdict


def rank(train_curves, test_curves):
    """Rank curves most-RRc (first overtone)-like first using improved shape statistics."""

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

        # Lag-mad: median absolute deviation of consecutive differences
        diffs = [abs(mags[i + 1] - mags[i]) for i in range(n - 1)]
        diffs.sort()
        lag_mad = diffs[len(diffs) // 2] if diffs else 0.0

        # Weighted std accounting for photometric errors: subtract expected noise variance
        err_var = sum(e * e for e in errs) / n if n > 0 else 0.0
        signal_std_sq = max(var - err_var, 1e-6)
        adj_std = math.sqrt(signal_std_sq)

        # Normalized amplitude proxy: std relative to noise
        noise_std = math.sqrt(err_var) if err_var > 0 else 1e-9
        snr_std = adj_std / noise_std if noise_std > 1e-9 else adj_std

        return {
            'std': std,
            'adj_std': adj_std,
            'snr_std': snr_std,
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
    adj_std_vals = sorted(f['adj_std'] for f in valid_train)
    snr_std_vals = sorted(f['snr_std'] for f in valid_train)
    skew_vals = sorted(abs(f['skew']) for f in valid_train)
    lag_vals = sorted(f['lag_mad'] for f in valid_train)

    n_tr = len(valid_train)

    def percentile(vals, q):
        idx = int(q * (n_tr - 1))
        return vals[idx]

    kurt_lo, kurt_hi = percentile(kurt_vals, 0.05), percentile(kurt_vals, 0.95)
    std_lo, std_hi = percentile(std_vals, 0.05), percentile(std_vals, 0.95)
    adj_std_lo, adj_std_hi = percentile(adj_std_vals, 0.05), percentile(adj_std_vals, 0.95)
    snr_std_lo, snr_std_hi = percentile(snr_std_vals, 0.05), percentile(snr_std_vals, 0.95)
    skew_med = percentile(skew_vals, 0.5)
    lag_lo, lag_hi = percentile(lag_vals, 0.05), percentile(lag_vals, 0.95)

    kurt_range = max(kurt_hi - kurt_lo, 1e-6)
    std_range = max(std_hi - std_lo, 1e-6)
    adj_std_range = max(adj_std_hi - adj_std_lo, 1e-6)
    snr_std_range = max(snr_std_hi - snr_std_lo, 1e-6)
    lag_range = max(lag_hi - lag_lo, 1e-6)

    def rrc_score(f):
        if f is None:
            return -999.0

        # Kurtosis: RRc mean kurt=1.754, RRab mean kurt=2.2649 -> lower kurt = more RRc-like
        kurt_norm = (f['kurt'] - kurt_lo) / kurt_range
        kurt_norm = max(0.0, min(1.0, kurt_norm))
        kurt_score = 1.0 - kurt_norm

        # Std: RRc mean std=0.1546, RRab mean std=0.2328 -> lower std = more RRc-like
        std_norm = (f['std'] - std_lo) / std_range
        std_norm = max(0.0, min(1.0, std_norm))
        std_score = 1.0 - std_norm

        # Adj std: corrected for noise
        adj_std_norm = (f['adj_std'] - adj_std_lo) / adj_std_range
        adj_std_norm = max(0.0, min(1.0, adj_std_norm))
        adj_std_score = 1.0 - adj_std_norm

        # SNR std: higher SNR means cleaner signal; RRc typically have lower amplitude but good SNR
        snr_std_norm = (f['snr_std'] - snr_std_lo) / snr_std_range
        snr_std_norm = max(0.0, min(1.0, snr_std_norm))
        # Lower raw std is RRc, but high SNR helps confirm it's real signal not noise artifact
        snr_score = snr_std_norm  # Higher SNR with low std is good for RRc

        # Skew: |skew| smaller for RRc (mean ~-0.003 vs -0.55)
        abs_skew = abs(f['skew'])
        skew_score = 1.0 - min(abs_skew / max(skew_med * 2.0, 1e-6), 1.0)

        # Lag-mad: lower for RRc (mean=0.2017 vs 0.2335)
        lag_norm = (f['lag_mad'] - lag_lo) / lag_range
        lag_norm = max(0.0, min(1.0, lag_norm))
        lag_score = 1.0 - lag_norm

        # Weighted blend: kurtosis dominates per feedback
        score = (0.50 * kurt_score +
                 0.20 * std_score +
                 0.10 * adj_std_score +
                 0.10 * skew_score +
                 0.05 * lag_score +
                 0.05 * snr_score)

        return score

    scored = [(rrc_score(f), i) for i, f in enumerate(test_feats)]
    scored.sort(key=lambda x: -x[0])

    result = [idx for _, idx in scored]
    return result
