# rank.py - Pulsation-mode discriminator for Gaia RR Lyrae light curves.
# Strategy: Noise-aware feature extraction + pseudo-labeling with logistic regression.
# Key improvement: Use formal errors to estimate noise variance and correct shape moments.
# The scientific note states that low-amplitude curves suffer from noise attenuation of moments.
# By estimating the noise contribution, we can "de-convolve" or rescale the skew/kurtosis features
# to recover the true underlying shape statistics, improving discrimination in the difficult low-SNR regime.

import math
import statistics
import heapq

def _weighted_stats(mags, errs):
    """Compute mean and weighted variance using formal errors."""
    n = len(mags)
    if n < 2:
        return 0.0, 0.0, 0.0
    
    # Simple mean for centering
    mu_simple = sum(mags) / n
    
    # Weighted mean and variance
    w_sum = 0.0
    wx_sum = 0.0
    wx2_sum = 0.0
    
    valid_count = 0
    for m, e in zip(mags, errs):
        if e > 1e-9:
            w = 1.0 / (e * e)
            w_sum += w
            wx_sum += w * m
            wx2_sum += w * m * m
            valid_count += 1
            
    if valid_count < 2 or w_sum < 1e-12:
        # Fallback to unweighted
        mu = sum(mags) / n
        var = sum((m - mu)**2 for m in mags) / (n - 1)
        return mu, math.sqrt(var), var
        
    mu_w = wx_sum / w_sum
    # Unbiased weighted variance estimator approximation
    var_w = (wx2_sum / w_sum) - (mu_w * mu_w)
    if var_w < 0: var_w = 0.0
    
    return mu_simple, math.sqrt(var_w), var_w

def _basic_stats(mags, errs):
    n = len(mags)
    if n < 2:
        return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
        
    mu_s, std_w, var_w = _weighted_stats(mags, errs)
    
    # Observed variance (unweighted) is often more stable for shape moments if weights are noisy
    mu_u = sum(mags) / n
    var_u = sum((m - mu_u)**2 for m in mags) / (n - 1)
    std_u = math.sqrt(var_u)
    
    # Estimate noise variance from errors
    err_sq_sum = sum(e*e for e in errs if e > 1e-9)
    n_errs = len([e for e in errs if e > 1e-9])
    var_noise_est = (err_sq_sum / n_errs) if n_errs > 0 else 0.0
    
    # Signal variance estimate: Var_obs - Var_noise
    # Clamp to non-negative
    var_signal = max(0.0, var_u - var_noise_est)
    std_signal = math.sqrt(var_signal)
    
    # SNR factor for moment correction
    # If noise is significant, observed moments are diluted towards Gaussian (0 skew/kurt).
    # Scaling factor: r = Var_signal / Var_obs
    if var_u > 1e-9:
        r = var_signal / var_u
    else:
        r = 0.0
        
    # Compute raw moments (unweighted)
    if std_u > 1e-9:
        s3 = sum(((m - mu_u) / std_u)**3 for m in mags) / n
        s4 = sum(((m - mu_u) / std_u)**4 for m in mags) / n
        skew_raw = s3
        kurt_raw = s4 - 3.0
    else:
        skew_raw = 0.0
        kurt_raw = 0.0
        
    # Correct moments by dividing by attenuation factor r^power
    # Avoid division by zero or small r which explodes the value
    if r > 1e-4:
        skew_corr = skew_raw / (r ** 1.5)
        kurt_corr = kurt_raw / (r ** 2.0)
    else:
        # If noise dominates, shape info is unreliable. Set to neutral/Gaussian-like?
        # Or keep raw but flag low SNR. Here we set to 0 to avoid outliers dominating ranking.
        skew_corr = 0.0
        kurt_corr = 0.0
        
    # Lag-mad (robust scale)
    diffs = sorted(abs(mags[i + 1] - mags[i]) for i in range(n - 1))
    lagmad_raw = diffs[len(diffs) // 2] if diffs else 0.0
    
    return std_signal, std_u, skew_corr, kurt_corr, r, var_noise_est

def _fit_harm_n(times, mags, P, nharm):
    """Fit harmonics up to nharm using ordinary least squares."""
    n = len(mags)
    if n < 3: return None
    
    omega = 2.0 * math.pi / P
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
            
        for r_idx in range(k):
            vr = vals[r_idx]
            B[r_idx] += y * vr
            for c_idx in range(k):
                A[r_idx][c_idx] += vr * vals[c_idx]
                
    coeffs = [0.0] * k
    
    # Gaussian elimination with partial pivoting
    try:
        M = [row[:] for row in A]
        V = B[:]
        
        for col in range(k):
            max_r = col
            max_val = abs(M[col][col])
            for r_idx in range(col + 1, k):
                if abs(M[r_idx][col]) > max_val:
                    max_val = abs(M[r_idx][col])
                    max_r = r_idx
            
            if max_val < 1e-9:
                return None
                
            if max_r != col:
                M[col], M[max_r] = M[max_r], M[col]
                V[col], V[max_r] = V[max_r], V[col]
                
            pivot = M[col][col]
            for r_idx in range(col + 1, k):
                factor = M[r_idx][col] / pivot
                if abs(factor) > 0:
                    for c_idx in range(col, k):
                        M[r_idx][c_idx] -= factor * M[col][c_idx]
                    V[r_idx] -= factor * V[col]
                    
        for r_idx in reversed(range(k)):
            s = V[r_idx]
            for c_idx in range(r_idx + 1, k):
                s -= M[r_idx][c_idx] * coeffs[c_idx]
            if abs(M[r_idx][r_idx]) < 1e-9: return None
            coeffs[r_idx] = s / M[r_idx][r_idx]
            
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
    step = 0.0080 
    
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
    
    std_signal, std_obs, skew_corr, kurt_corr, snr_ratio, var_noise = _basic_stats(mags, errs)
    
    # Get shape features from folded light curve
    amp1, amp2, h21, period = _get_best_period_and_shape(times, mags)
    
    return {
        "std": std_signal,       # Noise-corrected standard deviation
        "skew": skew_corr,       # Noise-corrected skewness
        "kurt": kurt_corr,       # Noise-corrected kurtosis
        "amp1": amp1,            # Amplitude of fundamental harmonic
        "h21": h21,              # Ratio of 2nd to 1st harmonic amplitude
        "snr": snr_ratio         # Signal-to-Total variance ratio (quality flag)
    }

FEATURES = ["kurt", "std", "skew", "amp1", "h21", "snr"]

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
    # RRc are sinusoidal (kurt ~ 0 or slightly negative), RRab sawtooth (kurt positive/high).
    # Also use skewness: RRab has strong negative skew, RRc near zero.
    # Combine for better pseudo-labeling.
    
    n_tr = len(tr_feats)
    n_rrc = int(0.25 * n_tr)  # ~25% are RRc
    
    # Score for pseudo-labeling: Low kurt and Low abs(skew) -> RRc
    # RRab: High Kurt, High Abs(Skew). RRc: Low Kurt, Low Abs(Skew).
    def pseudo_key(f):
        return f["kurt"] + 0.5 * abs(f["skew"])

    idx_by_pseudo = sorted(range(n_tr), key=lambda i: pseudo_key(tr_feats[i]))
    
    pseudo_labels = [0] * n_tr
    for i in range(n_rrc):
        pseudo_labels[idx_by_pseudo[i]] = 1

    w, b = fit_logistic(tr_z, pseudo_labels, iters=80, lr=0.3)

    scores = [logistic_p(z, w, b) for z in te_z]
    
    # Sort descending by probability of being RRc (score)
    order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
    return order
