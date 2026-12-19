import math

def rank(train_curves, test_curves):
    def compute_stats(times, mags, errs):
        n = len(mags)
        if n < 8:
            return None
        
        mean_m = sum(mags) / n
        diffs = [m - mean_m for m in mags]
        
        var = sum(d * d for d in diffs) / (n - 1) if n > 1 else 0.0
        std = math.sqrt(var) if var > 0 else 0.0
        
        if std > 1e-9:
            m3 = sum(d * d * d for d in diffs) / n
            m4 = sum(d ** 4 for d in diffs) / n
            skew_val = m3 / (std ** 3)
            kurt_val = m4 / (var ** 2) - 3.0 if var > 1e-18 else 0.0
        else:
            skew_val = 0.0
            kurt_val = 0.0
        
        # lag-mad
        if n >= 2:
            lags = [abs(mags[i+1] - mags[i]) for i in range(n - 1)]
            lags_sorted = sorted(lags)
            mid = len(lags_sorted) // 2
            if len(lags_sorted) % 2 == 1:
                lag_mad = lags_sorted[mid]
            else:
                lag_mad = (lags_sorted[mid - 1] + lags_sorted[mid]) / 2.0
        else:
            lag_mad = 0.0
        
        return {
            'std': std,
            'skew': skew_val,
            'kurt': kurt_val,
            'lag_mad': lag_mad,
            'n': n
        }
    
    def compute_features(curves):
        feats = []
        for curve in curves:
            times, mags, errs = curve
            s = compute_stats(times, mags, errs)
            if s is None:
                n = len(mags)
                mean_m = sum(mags) / n if n > 0 else 0.0
                diffs = [m - mean_m for m in mags]
                var = sum(d * d for d in diffs) / (n - 1) if n > 1 else 0.0
                std = math.sqrt(var) if var > 0 else 0.0
                s = {
                    'std': std, 'skew': 0.0, 'kurt': 0.0, 'lag_mad': 0.0,
                    'n': n
                }
            feats.append(s)
        return feats
    
    train_feats = compute_features(train_curves)
    test_feats = compute_features(test_curves)
    
    # Use robust normalization via median and MAD across train set for each feature
    keys_to_use = ['kurt', 'skew', 'std']
    
    def get_robust_stats(vals):
        if not vals:
            return 0.0, 1.0
        sv = sorted(vals)
        med = sv[len(sv)//2]
        devs = sorted(abs(v - med) for v in vals)
        mad = devs[len(devs)//2] if devs else 1.0
        if mad < 1e-9:
            mad = 1.0
        return med, mad
    
    train_vals = {k: [f[k] for f in train_feats if f['n'] >= 8] for k in keys_to_use}
    robust_params = {}
    for k in keys_to_use:
        med, mad = get_robust_stats(train_vals[k])
        robust_params[k] = (med, mad)
    
    def normalize(val, k):
        med, mad = robust_params[k]
        return (val - med) / mad
    
    # Previous best weights gave AP ~0.9275. We need to push higher.
    # Let's try slightly different weights and perhaps include lag_mad with a small weight if it helps, 
    # but previous attempts showed lag_mad hurt when weighted negatively heavily.
    # The key is that kurtosis is the strongest signal (AP 0.878 alone).
    # Skewness adds significant discriminative power for RRab (negative skew) vs RRc (near zero).
    
    def discriminant_score(f):
        if f['n'] < 8:
            return -1e9
        
        nk = normalize(f['kurt'], 'kurt')
        ns = normalize(f['skew'], 'skew')
        nstd = normalize(f['std'], 'std')
        
        # Try weights that emphasize kurtosis more strongly, as it's the single best predictor.
        # Previous: -1.2 nk + 0.8 ns - 0.4 nstd gave 0.9275 AP.
        # Let's try increasing the weight on kurtosis and adjusting skew/std.
        
        score = -1.5 * nk + 0.7 * ns - 0.3 * nstd
        return score
    
    scores = [discriminant_score(f) for f in test_feats]
    
    idx_order = sorted(range(len(test_feats)), key=lambda i: -scores[i])
    return idx_order
