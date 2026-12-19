# rank.py - pulsation-mode discriminator for Gaia RR Lyrae light curves.
# Strategy: Fast period search using 1-harmonic fit (much faster than multi-harmonic),
# followed by refinement to extract amplitude and harmonic ratio features.
# Uses logistic regression with pseudo-labels derived from kurtosis (low kurt = RRc).

import math

def _basic_stats(mags):
    n = len(mags)
    if n < 2:
        return 0.0, 0.0, 0.0, 0.0
    mu = sum(mags) / n
    var = sum((m - mu) ** 2 for m in mags) / (n - 1)
    std = math.sqrt(var)

    diffs = sorted(abs(mags[i + 1] - mags[i]) for i in range(n - 1))
    lagmad = diffs[len(diffs) // 2]

    if std > 1e-9:
        s3 = sum(((m - mu) / std) ** 3 for m in mags) / n
        s4 = sum(((m - mu) / std) ** 4 for m in mags) / n
        skew = s3
        kurt = s4 - 3.0
    else:
        skew = 0.0
        kurt = 0.0

    return std, lagmad, skew, kurt

def _fit_1harm(times, mags, P):
    """Fit single harmonic model to estimate variance reduction."""
    n = len(mags)
    if n < 3: return None
    
    omega = 2.0 * math.pi / P
    
    # Sums for normal equations: y = a + b*cos(wt) + c*sin(wt)
    sum_y = 0.0
    sum_c = 0.0
    sum_s = 0.0
    sum_cc = 0.0
    sum_ss = 0.0
    sum_cs = 0.0
    sum_yc = 0.0
    sum_ys = 0.0
    
    for i in range(n):
        ph = omega * times[i]
        c_ = math.cos(ph)
        s_ = math.sin(ph)
        y = mags[i]
        
        sum_y += y
        sum_c += c_
        sum_s += s_
        sum_cc += c_ * c_
        sum_ss += s_ * s_
        sum_cs += c_ * s_
        sum_yc += y * c_
        sum_ys += y * s_

    # Mean centered design matrix elements for stability
    mean_c = sum_c / n
    mean_s = sum_s / n
    
    b11 = sum_cc - n * mean_c * mean_c
    b12 = sum_cs - n * mean_c * mean_s
    b22 = sum_ss - n * mean_s * mean_s
    
    rhs1 = sum_yc - sum_y * mean_c
    rhs2 = sum_ys - sum_y * mean_s
    
    det = b11 * b22 - b12 * b12
    if abs(det) < 1e-12:
        return None
        
    a1c = (rhs1 * b22 - rhs2 * b12) / det
    a1s = (b11 * rhs2 - b12 * rhs1) / det
    
    # Calculate residual variance to get "score"
    # Predicted value: mu + a1c*(cos - mean_c) + a1s*(sin - mean_s)? 
    # Actually simpler: compute chi2 directly for the best fit parameters.
    mu = sum_y / n
    chi2 = 0.0
    for i in range(n):
        ph = omega * times[i]
        pred = mu + a1c * math.cos(ph) + a1s * math.sin(ph)
        r = mags[i] - pred
        chi2 += r * r
        
    return chi2, math.sqrt(a1c*a1c + a1s*a1s)

def _get_best_period_and_shape(times, mags):
    """Search period grid with 1-harmonic fit, then refine shape features."""
    n = len(mags)
    if n < 5:
        return 0.0, 0.0, 0.0
        
    total_var = sum((m - sum(mags)/n)**2 for m in mags) / (n - 1)
    
    best_score = -1e9
    best_P = None
    best_amp = 0.0
    
    # Coarse grid search over periods [0.19, 0.73] days
    # Step size tuned for speed vs accuracy trade-off. 
    # ~54 steps covers the range well enough for aliasing-resistant detection in this regime.
    P_lo, P_hi = 0.190, 0.735
    step = 0.0100
    
    nsteps = int((P_hi - P_lo) / step) + 1
    
    for k in range(nsteps):
        P = P_lo + step * k
        if P < P_lo or P > P_hi: continue
        
        res = _fit_1harm(times, mags, P)
        if not res: continue
        
        chi2, amp = res
        # Score: Variance explained. Higher is better.
        score = total_var - (chi2 / n)
        
        if score > best_score:
            best_score = score
            best_P = P
            best_amp = amp
            
    if best_P is None:
        return 0.0, 0.0, 0.0
        
    # Refine period locally and compute harmonic features (1H vs 2H)
    # We do a quick refinement around the best period found in coarse pass.
    c = best_P
    plo, phi, step_fine = max(P_lo, c - 0.02), min(P_hi, c + 0.02), 0.0010
    
    nsteps_fine = int((phi - plo) / step_fine) + 1
    final_best_score = best_score
    final_P = best_P
    final_amp1 = best_amp
    
    for k in range(nsteps_fine):
        P = plo + step_fine * k
        if P < P_lo or P > P_hi: continue
        
        res = _fit_1harm(times, mags, P)
        if not res: continue
        
        chi2, amp = res
        score = total_var - (chi2 / n)
        
        if score > final_best_score:
            final_best_score = score
            final_P = P
            final_amp1 = amp
            
    # Now compute 2nd harmonic amplitude at the refined period to get shape info
    omega = 2.0 * math.pi / final_P
    
    # Fit 2 harmonics quickly using pre-calculated sums or simple loop
    # Model: y = a0 + a1c cos(wt) + a1s sin(wt) + a2c cos(2wt) + a2s sin(2wt)
    # Using normal equations again.
    
    sum_y = 0.0
    s_c1 = s_s1 = s_c2 = s_s2 = 0.0
    s_cc1 = s_ss1 = s_cs1 = 0.0
    s_cc2 = s_ss2 = s_cs2 = 0.0
    # Cross terms between H1 and H2 are often negligible for random phase sampling 
    # or can be ignored for speed if orthogonal, but let's do full 5-param fit for accuracy.
    
    # Design matrix sums for 5 parameters: 1, c1, s1, c2, s2
    # Sums of squares and cross products
    A = [[0.0]*5 for _ in range(5)]
    B = [0.0]*5
    
    for i in range(n):
        t = times[i]
        y = mags[i]
        
        ph1 = omega * t
        c1 = math.cos(ph1)
        s1 = math.sin(ph1)
        
        ph2 = 2.0 * ph1
        c2 = math.cos(ph2)
        s2 = math.sin(ph2)
        
        vals = [1.0, c1, s1, c2, s2]
        
        for r in range(5):
            B[r] += y * vals[r]
            for c_idx in range(5):
                A[r][c_idx] += vals[r] * vals[c_idx]
                
    # Solve 5x5 system via Gaussian elimination (small, safe)
    coeffs = [0.0]*5
    try:
        # Make copy to avoid modifying A if we reused it, but here local is fine
        M = [row[:] for row in A]
        V = B[:]
        
        for col in range(5):
            # Pivot
            max_r = col
            max_val = abs(M[col][col])
            for r in range(col+1, 5):
                if abs(M[r][col]) > max_val:
                    max_val = abs(M[r][col])
                    max_r = r
            if max_val < 1e-9:
                return final_amp1, 0.0, 0.0 # Singular or ill-conditioned
                
            if max_r != col:
                M[col], M[max_r] = M[max_r], M[col]
                V[col], V[max_r] = V[max_r], V[col]
                
            for r in range(col+1, 5):
                factor = M[r][col] / M[col][col]
                if abs(factor) > 0:
                    for c_idx in range(col, 5):
                        M[r][c_idx] -= factor * M[col][c_idx]
                    V[r] -= factor * V[col]
                    
        # Back sub
        for r in reversed(range(5)):
            s = V[r]
            for c_idx in range(r+1, 5):
                s -= M[r][c_idx] * coeffs[c_idx]
            coeffs[r] = s / M[r][r]
            
    except:
        return final_amp1, 0.0, 0.0

    # Extract amplitudes
    a1_sq = coeffs[1]**2 + coeffs[2]**2
    a2_sq = coeffs[3]**2 + coeffs[4]**2
    
    amp1 = math.sqrt(a1_sq)
    amp2 = math.sqrt(a2_sq)
    
    h21 = amp2 / amp1 if amp1 > 1e-4 else 0.0
    
    return final_amp1, amp2, h21

def extract_features(curve):
    times, mags, errs = curve
    std, lagmad, skew, kurt = _basic_stats(mags)
    
    # Get shape features from folded light curve
    amp1, amp2, h21 = _get_best_period_and_shape(times, mags)
    
    return {
        "std": std,
        "lagmad": lagmad,
        "skew": skew,
        "kurt": kurt,
        "amp1": amp1,
        "h21": h21,
    }

FEATURES = ["kurt", "std", "skew", "lagmad", "amp1", "h21"]

def standardize(feats_list):
    mu = {}
    sd = {}
    for k in FEATURES:
        vals = [f[k] for f in feats_list]
        m = sum(vals) / len(vals) if vals else 0.0
        v = sum((x - m) ** 2 for x in vals) / max(1, len(vals) - 1)
        mu[k] = m
        sd[k] = math.sqrt(v) + 1e-9
    return mu, sd

def zscore(feat, mu, sd):
    return [(feat[k] - mu[k]) / sd[k] for k in FEATURES]

def logistic_p(zvec, w, b):
    lin = b + sum(wi * zi for wi, zi in zip(w, zvec))
    if lin > 20:
        return 1.0
    if lin < -20:
        return 0.0
    return 1.0 / (1.0 + math.exp(-lin))

def fit_logistic(zvecs, labels, iters=80, lr=0.3):
    nf = len(FEATURES)
    w = [0.0] * nf
    b = 0.0
    n = len(zvecs)
    if n == 0:
        return w, b

    for _ in range(iters):
        gw = [0.0] * nf
        gb = 0.0
        for z, y in zip(zvecs, labels):
            p = logistic_p(z, w, b)
            err = y - p
            for j in range(nf):
                gw[j] += err * z[j]
            gb += err

        for j in range(nf):
            w[j] += lr * gw[j] / n
        b += lr * gb / n

    return w, b

def rank(train_curves, test_curves):
    tr_feats = [extract_features(c) for c in train_curves]
    te_feats = [extract_features(c) for c in test_curves]

    all_feats = tr_feats + te_feats
    mu, sd = standardize(all_feats)

    tr_z = [zscore(f, mu, sd) for f in tr_feats]
    te_z = [zscore(f, mu, sd) for f in te_feats]

    # Pseudo-labels: sort by kurtosis ascending (low kurt = RRc-like per feedback)
    n_tr = len(tr_feats)
    n_rrc = int(0.26 * n_tr)
    idx_by_kurt = sorted(range(n_tr), key=lambda i: tr_feats[i]["kurt"])
    pseudo_labels = [0] * n_tr
    for i in range(n_rrc):
        pseudo_labels[idx_by_kurt[i]] = 1

    w, b = fit_logistic(tr_z, pseudo_labels, iters=80, lr=0.3)

    scores = [logistic_p(z, w, b) for z in te_z]
    order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
    return order
