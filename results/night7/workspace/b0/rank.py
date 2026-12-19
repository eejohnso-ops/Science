import math

def _basic_stats(mags):
    n = len(mags)
    if n < 2:
        return 0.0, 0.0, 0.0, 0.0
    mu = sum(mags) / n
    var = sum((m - mu) ** 2 for m in mags) / (n - 1)
    std = math.sqrt(var)

    diffs = sorted(abs(mags[i + 1] - mags[i]) for i in range(n - 1))
    lagmad = diffs[len(diffs) // 2] if len(diffs) > 0 else 0.0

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
    n = len(mags)
    if n < 3:
        return None
    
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
            if abs(M[r][r]) < 1e-9:
                return None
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
        if P < P_lo or P > P_hi:
            continue
        
        res = _fit_harm_n(times, mags, P, 1)
        if not res:
            continue
        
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
        if P < P_lo or P > P_hi:
            continue
        
        res = _fit_harm_n(times, mags, P, 1)
        if not res:
            continue
        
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
    
    # Calculate mean squared error to estimate noise variance
    n = len(errs)
    if n > 0:
        mse = sum(e*e for e in errs) / n
    else:
        mse = 0.0
        
    # Noise variance estimate
    var_noise = mse
    
    # Observed variance
    var_obs = std * std
    
    # Corrected signal variance (clamped to non-negative)
    var_signal = max(0.0, var_obs - var_noise)
    std_corrected = math.sqrt(var_signal) if var_signal > 0 else 0.0
    
    # Get shape features from folded light curve
    amp1, amp2, h21, period = _get_best_period_and_shape(times, mags)
    
    return {
        "std": std,
        "lagmad": lagmad,
        "skew": skew,
        "kurt": kurt,
        "amp1": amp1,
        "h21": h21,
        "var_noise": var_noise,
        "var_obs": var_obs,
        "std_corrected": std_corrected,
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

    # Pseudo-labels: sort by a composite score that accounts for noise attenuation.
    # The key insight is that low-amplitude curves have their shape moments attenuated by noise.
    # We want to identify RRc (first overtone) which are nearly sinusoidal, small amplitude.
    # RRab are sawtooth, larger amplitude, negative skew.
    
    n_tr = len(tr_feats)
    n_rrc = int(0.26 * n_tr)
    
    # Composite score for pseudo-labeling:
    # We want curves that look "more Gaussian" (low kurtosis) and "less skewed".
    # However, noise makes everything look more Gaussian. 
    # So we should prefer low kurtosis AND low noise variance? No, RRc can have low SNR too.
    # Actually, if a curve has high noise variance, its observed kurtosis is pulled toward 0 (Gaussian).
    # A true RRab with high noise might look like RRc in moments.
    # To counteract this, we can weight the pseudo-labeling score by signal-to-noise.
    # Curves with low SNR are ambiguous. We should be more conservative there?
    
    # Let's try a refined pseudo-key:
    # Use kurtosis but penalize high noise variance slightly to avoid labeling noisy RRab as RRc.
    # Or better: use the corrected standard deviation and shape features.
    
    def pseudo_key(f):
        # Base score from starter: kurt + 0.5 * abs(skew)
        # Kurtosis: RRc ~ -1 to 0, RRab > 0 (often higher)
        # Skew: RRc ~ 0, RRab < 0 (negative)
        
        # Noise attenuation effect:
        # Observed kurt = True Kurt * (Var_Signal / Var_Obs)^2 + ... (roughly)
        # If noise is high, observed kurt -> 0.
        # So a noisy RRab might have low observed kurt.
        # To distinguish, we look at amplitude/shape strength relative to noise.
        
        base_k = f["kurt"] + 0.5 * abs(f["skew"])
        
        # Signal-to-noise proxy
        snr = f["var_obs"] / (f["var_noise"] + 1e-9)
        
        # If SNR is low, the shape stats are unreliable. 
        # We can down-weight the "RRc-ness" for low SNR curves to avoid false positives?
        # Or, we can use amplitude-based features which are more robust if period search works well.
        
        # Let's try incorporating amp1 (amplitude of first harmonic) which is a strong discriminator.
        # RRab usually have larger amp1 than RRc.
        # High amp1 -> likely RRab -> high key value (so sorted later, not in top RRc)
        # Low amp1 -> likely RRc -> low key value
        
        # Combine: 
        # We want low kurt, low abs(skew), low amp1 for RRc.
        
        return base_k + 0.5 * f["amp1"]

    idx_by_pseudo = sorted(range(n_tr), key=lambda i: pseudo_key(tr_feats[i]))
    
    pseudo_labels = [0] * n_tr
    for i in range(n_rrc):
        pseudo_labels[idx_by_pseudo[i]] = 1

    w, b = fit_logistic(tr_z, pseudo_labels, iters=80, lr=0.3)

    scores = [logistic_p(z, w, b) for z in te_z]
    
    # Post-processing: Noise-aware score adjustment
    # If a test curve has very low SNR, the logistic model's confidence might be misplaced 
    # because it was trained on pseudo-labels that might have been biased by noise.
    # We can blend the logistic score with a "raw shape" score weighted by SNR.
    
    final_scores = []
    for i, f in enumerate(te_feats):
        p_logistic = scores[i]
        
        # Raw heuristic score: RRc-like means low kurt, low abs skew, low amp1
        # Normalize these to [0, 1] roughly based on training stats? 
        # Simpler: use the same pseudo_key logic for test features to get a raw rank.
        raw_score = -pseudo_key(f) # Higher is more RRc-like
        
        # SNR weight: if SNR is low, trust raw shape less? Or trust logistic more?
        # The starter achieved 0.9637 with just logistic on pseudo-labels.
        # The failure mode is low amplitude/noise.
        
        snr = f["var_obs"] / (f["var_noise"] + 1e-9)
        
        # If SNR < threshold, the shape moments are heavily distorted.
        # Maybe we should rely more on period search amplitude?
        # amp1 is directly from period search, which might be robust to noise if period is found.
        
        # Let's try a simple blend: 
        # If SNR is high, use logistic score.
        # If SNR is low, use a score based primarily on amp1 (smaller = more RRc).
        
        snr_thresh = 2.0
        
        if snr < snr_thresh:
            # Rely on amplitude and basic shape stats directly
            # Lower kurtosis and lower amplitude are good for RRc
            alt_score = -f["kurt"] - f["amp1"] 
            final_scores.append(alt_score)
        else:
            final_scores.append(p_logistic)

    order = sorted(range(len(final_scores)), key=lambda i: (-final_scores[i], i))
    return order
