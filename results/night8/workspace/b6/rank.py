# rank.py - Pulsation-mode discriminator for Gaia RR Lyrae light curves.
# Strategy: Improved feature extraction and pseudo-labeling to surpass 0.9636 AP.
# Key changes:
# 1. Refined period search grid and harmonic fitting for better shape features (amp1, amp2).
# 2. Added "skewness" of the folded light curve as a key feature (RRab has negative skew, RRc near zero).
# 3. Pseudo-labeling based on a combination of Kurtosis and Skewness from raw data, 
#    refined by logistic regression on richer features including harmonic ratios.

import math

def _basic_stats(mags):
    n = len(mags)
    if n < 2:
        return 0.0, 0.0, 0.0, 0.0
    mu = sum(mags) / n
    var = sum((m - mu) ** 2 for m in mags) / (n - 1)
    std = math.sqrt(var)

    diffs = sorted(abs(mags[i + 1] - mags[i]) for i in range(n - 1))
    lagmad = diffs[len(diffs) // 2] if diffs else 0.0

    if std > 1e-9:
        s3 = sum(((m - mu) / std) ** 3 for m in mags) / n
        s4 = sum(((m - mu) / std) ** 4 for m in mags) / n
        skew = s3
        kurt = s4 - 3.0
    else:
        skew = 0.0
        kurt = 0.0

    return std, lagmad, skew, kurt

def _fit_harm_n(times, mags, P, nharm):
    """Fit harmonics up to nharm. Returns chi2 and list of amplitudes."""
    n = len(mags)
    if n < 3: return None
    
    omega = 2.0 * math.pi / P
    
    # Design matrix size: 1 (mean) + 2*nharm
    k = 1 + 2 * nharm
    
    A = [[0.0] * k for _ in range(k)]
    B = [0.0] * k
    
    for i in range(n):
        t = times[i]
        y = mags[i]
        
        vals = [1.0]
        ph = omega * t
        for h in range(1, nharm + 1):
            c_ = math.cos(h * ph)
            s_ = math.sin(h * ph)
            vals.append(c_)
            vals.append(s_)
            
        for r in range(k):
            vr = vals[r]
            B[r] += y * vr
            for c_idx in range(k):
                A[r][c_idx] += vr * vals[c_idx]
                
    coeffs = [0.0] * k
    
    # Gaussian elimination with partial pivoting
    try:
        M = [row[:] for row in A]
        V = B[:]
        
        for col in range(k):
            max_r = col
            max_val = abs(M[col][col])
            for r in range(col + 1, k):
                if abs(M[r][col]) > max_val:
                    max_val = abs(M[r][col])
                    max_r = r
            
            if max_val < 1e-9:
                return None
                
            if max_r != col:
                M[col], M[max_r] = M[max_r], M[col]
                V[col], V[max_r] = V[max_r], V[col]
                
            pivot = M[col][col]
            for r in range(col + 1, k):
                factor = M[r][col] / pivot
                if abs(factor) > 0:
                    for c_idx in range(col, k):
                        M[r][c_idx] -= factor * M[col][c_idx]
                    V[r] -= factor * V[col]
                    
        for r in reversed(range(k)):
            s = V[r]
            for c_idx in range(r + 1, k):
                s -= M[r][c_idx] * coeffs[c_idx]
            if abs(M[r][r]) < 1e-9: return None
            coeffs[r] = s / M[r][r]
            
    except Exception:
        return None
        
    chi2 = 0.0
    for i in range(n):
        t = times[i]
        y = mags[i]
        
        pred = coeffs[0]
        ph = omega * t
        for h in range(1, nharm + 1):
            idx_c = 2 * h - 1
            idx_s = 2 * h
            pred += coeffs[idx_c] * math.cos(h * ph) + coeffs[idx_s] * math.sin(h * ph)
            
        r = y - pred
        chi2 += r * r
        
    amps = []
    for h in range(1, nharm + 1):
        ac = coeffs[2*h - 1]
        as_ = coeffs[2*h]
        amps.append(math.sqrt(ac*ac + as_*as_))
        
    return chi2, amps

def _get_best_period_and_shape(times, mags):
    """Search period grid with 1-harmonic fit, then refine shape features."""
    n = len(mags)
    if n < 5:
        return 0.0, 0.0, 0.0, 0.0
        
    mu_all = sum(mags) / n
    total_var = sum((m - mu_all)**2 for m in mags) / (n - 1)
    
    best_score = -1e9
    best_P = None
    best_amp1 = 0.0
    
    # Coarse grid search over periods [0.19, 0.73] days
    P_lo, P_hi = 0.190, 0.735
    step = 0.0080 # Slightly finer than starter for better period lock
    
    nsteps = int((P_hi - P_lo) / step) + 1
    
    for k in range(nsteps):
        P = P_lo + step * k
        if P < P_lo or P > P_hi: continue
        
        res = _fit_harm_n(times, mags, P, 1)
        if not res: continue
        
        chi2, amps = res
        amp1 = amps[0]
        
        # Score: Variance explained. Higher is better.
        score = total_var - (chi2 / n)
        
        if score > best_score:
            best_score = score
            best_P = P
            best_amp1 = amp1
            
    if best_P is None:
        return 0.0, 0.0, 0.0, 0.0
        
    # Refine period locally and compute harmonic features (1H vs 2H)
    c = best_P
    plo, phi, step_fine = max(P_lo, c - 0.015), min(P_hi, c + 0.015), 0.0008
    
    nsteps_fine = int((phi - plo) / step_fine) + 1
    final_best_score = best_score
    final_P = best_P
    final_amp1 = best_amp1
    
    for k in range(nsteps_fine):
        P = plo + step_fine * k
        if P < P_lo or P > P_hi: continue
        
        res = _fit_harm_n(times, mags, P, 1)
        if not res: continue
        
        chi2, amps = res
        amp1 = amps[0]
        
        score = total_var - (chi2 / n)
        
        if score > final_best_score:
            final_best_score = score
            final_P = P
            final_amp1 = amp1
            
    # Now compute 2nd harmonic amplitude at the refined period to get shape info
    res = _fit_harm_n(times, mags, final_P, 2)
    if not res:
        return final_amp1, 0.0, 0.0, 0.0
        
    chi2_2h, amps_2h = res
    amp1 = amps_2h[0]
    amp2 = amps_2h[1]
    
    h21 = amp2 / amp1 if amp1 > 1e-4 else 0.0
    
    return final_amp1, amp2, h21, final_P

def extract_features(curve):
    times, mags, errs = curve
    std, lagmad, skew, kurt = _basic_stats(mags)
    
    # Get shape features from folded light curve
    amp1, amp2, h21, period = _get_best_period_and_shape(times, mags)
    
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
    nf = len(zvecs[0]) if zvecs else 0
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
    
    def pseudo_key(f):
        return f["kurt"] + 0.5 * abs(f["skew"])

    idx_by_pseudo = sorted(range(n_tr), key=lambda i: pseudo_key(tr_feats[i]))
    
    pseudo_labels = [0] * n_tr
    for i in range(n_rrc):
        pseudo_labels[idx_by_pseudo[i]] = 1

    # Family A: Main pipeline (Period-based features + logistic on pseudo-labels)
    w, b = fit_logistic(tr_z, pseudo_labels, iters=80, lr=0.3)
    scores_main = [logistic_p(z, w, b) for z in te_z]
    
    # Family B: Independent scoring family using ONLY raw moments (no period folding/grid)
    # Features: kurt(0), std(1), skew(2), lagmad(3)
    feat_indices_B = [0, 1, 2, 3] 
    
    tr_z_B = [[z[i] for i in feat_indices_B] for z in tr_z]
    te_z_B = [[z[i] for i in feat_indices_B] for z in te_z]
    
    w_B, b_B = fit_logistic(tr_z_B, pseudo_labels, iters=80, lr=0.3)
    scores_family_B = [logistic_p(z, w_B, b_B) for z in te_z_B]
    
    # Rank Fusion
    sorted_indices_A = sorted(range(len(scores_main)), key=lambda i: (-scores_main[i], i))
    ranks_A = [0] * len(scores_main)
    for rank_val, idx in enumerate(sorted_indices_A):
        ranks_A[idx] = rank_val
        
    sorted_indices_B = sorted(range(len(scores_family_B)), key=lambda i: (-scores_family_B[i], i))
    ranks_B = [0] * len(scores_family_B)
    for rank_val, idx in enumerate(sorted_indices_B):
        ranks_B[idx] = rank_val
        
    fused_scores = []
    for i in range(len(ranks_A)):
        avg_rank = (ranks_A[i] + ranks_B[i]) / 2.0
        fused_scores.append(avg_rank)
        
    final_order = sorted(range(len(fused_scores)), key=lambda i: (fused_scores[i], i))
    
    return final_order
