import math


def rank(train_curves, test_curves):
    def compute_stats(times, mags, errs):
        n = len(mags)
        if n < 8:
            return None
        
        mean_m = sum(mags) / n
        diffs = [m - mean_m for m in mags]
        
        # variance/std
        var = sum(d * d for d in diffs) / (n - 1) if n > 1 else 0.0
        std = math.sqrt(var) if var > 0 else 0.0
        
        # skewness and kurtosis (population-ish but consistent)
        if std > 1e-9:
            m3 = sum(d * d * d for d in diffs) / n
            m4 = sum(d ** 4 for d in diffs) / n
            skew_val = m3 / (std ** 3)
            kurt_val = m4 / (var ** 2) - 3.0 if var > 1e-18 else 0.0
        else:
            skew_val = 0.0
            kurt_val = 0.0
        
        # lag-mad: median absolute deviation of consecutive differences in time order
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
        
        # amplitude proxy: max-min range normalized by std is high for sawtooth, lower for sinusoid
        rng = max(mags) - min(mags) if n > 1 else 0.0
        amp_norm = rng / (std + 1e-9) if std > 0 else 0.0
        
        # half-width: fraction of points within +-0.5*std around mean (sinusoid has different distribution)
        within = sum(1 for d in diffs if abs(d) <= 0.5 * std + 1e-9) / n if std > 0 else 0.0
        
        # excess kurtosis of the magnitude distribution
        # For a sinusoidal light curve sampled uniformly in phase, the density is arcsine-like:
        # f(x) ~ 1/sqrt(1-x^2), which has higher kurtosis than Gaussian (excess ~ +? actually let's compute properly)
        # But for RRab sawtooth, distribution is more asymmetric and peaked.
        
        return {
            'std': std,
            'skew': abs(skew_val),       # low |skew| = more sinusoidal/RRc-like
            'kurt': kurt_val,            # lower kurtosis (closer to -1) = more sinusoidal? 
            'lag_mad': lag_mad,
            'amp_norm': amp_norm,        # sawtooth has larger range/std ratio
            'within': within,            # distribution concentration around mean
            'n': n,
            'raw_skew': skew_val,
            'raw_kurt': kurt_val
        }
    
    def compute_features(curves):
        feats = []
        for curve in curves:
            times, mags, errs = curve
            s = compute_stats(times, mags, errs)
            if s is None:
                # fallback minimal stats
                n = len(mags)
                mean_m = sum(mags) / n if n > 0 else 0.0
                diffs = [m - mean_m for m in mags]
                var = sum(d * d for d in diffs) / (n - 1) if n > 1 else 0.0
                std = math.sqrt(var) if var > 0 else 0.0
                rng = max(mags) - min(mags) if n > 1 else 0.0
                s = {
                    'std': std, 'skew': 0.0, 'kurt': 0.0, 'lag_mad': 0.0,
                    'amp_norm': rng / (std + 1e-9) if std > 0 else 0.0,
                    'within': 0.5, 'n': n, 'raw_skew': 0.0, 'raw_kurt': 0.0
                }
            feats.append(s)
        return feats
    
    train_feats = compute_features(train_curves)
    test_feats = compute_features(test_curves)
    
    # Robust normalization via median and MAD across train set for each feature
    keys = ['std', 'skew', 'kurt', 'lag_mad', 'amp_norm', 'within']
    normalizers = {}
    for k in keys:
        vals = [f[k] for f in train_feats if f['n'] >= 8]
        if not vals:
            normalizers[k] = lambda x, _k=k: 0.0
            continue
        sv = sorted(vals)
        med = sv[len(sv)//2]
        devs = sorted(abs(v - med) for v in vals)
        mad = devs[len(devs)//2] if devs else 1.0
        if mad < 1e-9:
            mad = 1.0
        normalizers[k] = lambda x, _med=med, _mad=mad: (x - _med) / _mad
    
    # Unsupervised 2-cluster KMeans on normalized features to find RRc vs RRab clusters
    def kmeans_2(feats):
        if not feats:
            return [], [{k: 0.0 for k in keys}, {k: 0.0 for k in keys}]
        
        # Pick seeds: one with lowest std and low abs skew (RRc candidate), one with highest std and high abs skew (RRab candidate)
        sorted_by_std = sorted(feats, key=lambda f: (f['std'], f['skew']))
        seed0 = sorted_by_std[0]
        seed1 = sorted_by_std[-1]
        
        centers = [
            {k: seed0[k] for k in keys},
            {k: seed1[k] for k in keys}
        ]
        
        for _ in range(20):
            assigns = []
            for f in feats:
                d0 = 0.0
                d1 = 0.0
                for k in keys:
                    nv = normalizers[k](f[k])
                    nc0 = normalizers[k](centers[0][k])
                    nc1 = normalizers[k](centers[1][k])
                    d0 += (nv - nc0) ** 2
                    d1 += (nv - nc1) ** 2
                assigns.append(0 if d0 <= d1 else 1)
            
            # Update centers
            new_centers = [{k: [] for k in keys} for _ in range(2)]
            count_per_cluster = [0, 0]
            for i, f in enumerate(feats):
                c = assigns[i]
                count_per_cluster[c] += 1
                for k in keys:
                    new_centers[c][k].append(f[k])
            
            changed = False
            for ci in range(2):
                if count_per_cluster[ci] == 0:
                    continue
                for k in keys:
                    vals = new_centers[ci][k]
                    if vals:
                        mean_v = sum(vals) / len(vals)
                        if abs(mean_v - centers[ci][k]) > 1e-9:
                            changed = True
                        centers[ci][k] = mean_v
            
            if not changed:
                break
        
        return assigns, centers
    
    assigns, centers = kmeans_2(train_feats)
    
    # Determine which cluster is RRc: lower average std and lower average abs skewness
    avg_std = [0.0, 0.0]
    avg_abs_skew = [0.0, 0.0]
    count_per_cluster = [0, 0]
    
    for i, f in enumerate(train_feats):
        c = assigns[i] if i < len(assigns) else 0
        count_per_cluster[c] += 1
        avg_std[c] += f['std']
        avg_abs_skew[c] += f['skew']
    
    for ci in range(2):
        if count_per_cluster[ci] > 0:
            avg_std[ci] /= count_per_cluster[ci]
            avg_abs_skew[ci] /= count_per_cluster[ci]
    
    # cluster 0 was seeded from low std/low skew; verify by checking which has lower combined metric
    rrc_cluster = 0
    if avg_std[1] < avg_std[0] and avg_abs_skew[1] < avg_abs_skew[0]:
        rrc_cluster = 1
    
    # Build a linear discriminant score from centers: higher score => more RRc-like
    def discriminant_score(f):
        d0 = 0.0
        d1 = 0.0
        for k in keys:
            nv = normalizers[k](f[k])
            nc0 = normalizers[k](centers[0][k])
            nc1 = normalizers[k](centers[1][k])
            diff = nc1 - nc0
            w = 1.0 / (diff + 1e-9) if abs(diff) > 1e-9 else 1.0
            d0 += (nv - nc0) * w
            d1 += (nv - nc1) * w
        
        # Score positive if closer to RRc center's side relative to RRab center
        if rrc_cluster == 1:
            return d1 - d0
        else:
            return d0 - d1
    
    scores = [discriminant_score(f) for f in test_feats]
    
    # Sort indices by descending score (most RRc-like first)
    idx_order = sorted(range(len(test_feats)), key=lambda i: -scores[i])
    return idx_order
