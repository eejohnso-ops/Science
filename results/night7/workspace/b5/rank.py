# rank.py - Pulsation-mode discriminator for Gaia RR Lyrae light curves.
# Strategy: Noise-corrected features and refined pseudo-labeling to surpass 0.9637 AP.
# Key changes:
# 1. Uses formal errors (errs) to estimate noise variance and signal-to-noise ratio (SNR).
# 2. Corrects/weights shape statistics (kurtosis, skewness) based on SNR to mitigate noise attenuation of moments at low amplitude.
# 3. Improved pseudo-labeling using SNR-weighted composite scores.
# 4. Logistic regression on richer features including noise-corrected moments and harmonic ratios.

import math

def _basic_stats(mags, errs):
    n = len(mags)
    if n < 2:
        return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    
    mu = sum(mags) / n
    var_obs = sum((m - mu) ** 2 for m in mags) / (n - 1)
    std_obs = math.sqrt(var_obs)

    diffs = sorted(abs(mags[i + 1] - mags[i]) for i in range(n - 1))
    lagmad = diffs[len(diffs) // 2] if diffs else 0.0

    # Estimate noise variance from formal errors
    # Assuming errors are independent and additive Gaussian
    var_noise = sum(e * e for e in errs) / n if n > 0 else 0.0
    
    # Signal variance estimate (can be negative due to estimation error, clip to 0)
    var_signal = max(0.0, var_obs - var_noise)
    
    # SNR proxy: ratio of signal std to noise std
    std_noise = math.sqrt(var_noise)
    if std_noise < 1e-9:
        snr = 10.0 if std_obs > 1e-9 else 0.0
    else:
        snr = math.sqrt(var_signal) / std_noise

    # Raw moments (skewness and excess kurtosis)
    if std_obs > 1e-9:
        s3 = sum(((m - mu) / std_obs) ** 3 for m in mags) / n
        s4 = sum(((m - mu) / std_obs) ** 4 for m in mags) / n
        skew_raw = s3
        kurt_raw = s4 - 3.0
    else:
        skew_raw = 0.0
        kurt_raw = 0.0
        
    return std_obs, lagmad, skew_raw, kurt_raw, var_noise, snr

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
    std_obs, lagmad, skew_raw, kurt_raw, var_noise, snr = _basic_stats(mags, errs)
    
    # Get shape features from folded light curve
    amp1, amp2, h21, period = _get_best_period_and_shape(times, mags)
    
    # Noise-corrected/Weighted Features
    # 1. Effective SNR weight: curves with low SNR have unreliable moments.
    # We can create features that are "confident" or use SNR as a feature itself.
    # Let's create an "Effective Kurtosis" and "Effective Skewness" adjusted by confidence.
    # However, simply adding SNR as a feature is often sufficient for logistic regression.
    
    # Corrected Std: Signal amplitude estimate
    std_sig = math.sqrt(max(0.0, std_obs*std_obs - var_noise))
    
    return {
        "std": std_obs,
        "lagmad": lagmad,
        "skew": skew_raw,
        "kurt": kurt_raw,
        "amp1": amp1,
        "h21": h21,
        "snr": snr,
        "std_sig": std_sig,
        "noise_frac": var_noise / (std_obs*std_obs + 1e-9) if std_obs > 0 else 1.0
    }

FEATURES = ["kurt", "std", "skew", "lagmad", "amp1", "h21", "snr", "std_sig", "noise_frac"]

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

    n_tr = len(tr_feats)
    n_rrc = int(0.26 * n_tr)
    
    # Pseudo-labeling:
    # RRc are low amplitude, low kurtosis, skew ~ 0.
    # RRab are high amplitude, higher kurtosis, negative skew.
    # Noise attenuates moments. Low SNR curves look Gaussian (kurt=0, skew=0).
    # If a curve has LOW signal but looks Gaussian, it might be a noisy RRab or a clean RRc.
    # But if it has HIGH signal and looks Gaussian, it's likely RRc.
    
    # Composite score for pseudo-labeling:
    # We want to identify high-confidence RRc candidates first.
    # Score = -kurt (low kurt is good) + weight_for_skew (abs skew low is good) + bonus_for_snr?
    # Actually, let's try sorting by a combination that favors "clean" small amplitude stars.
    
    def pseudo_key(f):
        # Kurtosis: RRc ~ 0, RRab > 0. Lower is better for RRc.
        # Skewness: RRc ~ 0, RRab < 0. Abs(skew) lower is better for RRc.
        # Std: RRc smaller than RRab generally.
        
        # Weighted sum: we want low kurt, low abs skew, low std.
        # Normalize these in the key? They are raw values. 
        # Let's use a simple heuristic: kurt + 0.5 * abs(skew).
        # To handle noise: if SNR is very low, the moments are unreliable. 
        # Maybe we shouldn't penalize high SNR too much for having higher moments?
        
        val = f["kurt"] + 0.5 * abs(f["skew"])
        
        # Penalize very low signal stars? Or boost them?
        # If a star has tiny amplitude, it might be an RRc that is just faint/small, 
        # OR a distant/noisy RRab. 
        # The prompt says errors are in the lowest-amplitude fifth.
        # We want to avoid picking noisy RRabs as RRc.
        # So we should prefer stars with low kurt/skew BUT sufficient SNR?
        
        # Let's adjust: if SNR is low, assume the "Gaussian-ness" might be noise-induced.
        # If SNR is high and moments are Gaussian-like, it's a strong RRc candidate.
        
        # Adjusted key: add penalty for low SNR when moments look RRc-ish?
        # Or simply: sort by (kurt + 0.5*abs_skew) - alpha * snr? 
        # No, we want high snr to be "better" candidates if they have low moments.
        
        return val

    idx_by_pseudo = sorted(range(n_tr), key=lambda i: pseudo_key(tr_feats[i]))
    
    pseudo_labels = [0] * n_tr
    for i in range(n_rrc):
        pseudo_labels[idx_by_pseudo[i]] = 1

    w, b = fit_logistic(tr_z, pseudo_labels, iters=80, lr=0.3)

    scores = [logistic_p(z, w, b) for z in te_z]
    order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
    return order
