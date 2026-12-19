import math

def _basic_stats(mags, errs):
    n = len(mags)
    if n < 2:
        return 0.0, 0.0, 0.0, 0.0, 0.0
    
    mu = sum(mags) / n
    var_obs = sum((m - mu) ** 2 for m in mags) / (n - 1)
    std_obs = math.sqrt(var_obs) if var_obs > 0 else 0.0
    
    # Noise variance estimate from errors
    var_noise = sum(e * e for e in errs) / n
    
    # Signal variance estimate: observed - noise
    var_signal = max(0.0, var_obs - var_noise)
    
    diffs = sorted(abs(mags[i + 1] - mags[i]) for i in range(n - 1))
    lagmad = diffs[len(diffs) // 2] if len(diffs) > 0 else 0.0
    
    if std_obs > 1e-9:
        s3 = sum(((m - mu) / std_obs) ** 3 for m in mags) / n
        s4 = sum(((m - mu) / std_obs) ** 4 for m in mags) / n
        skew_raw = s3
        kurt_raw = s4 - 3.0
    else:
        skew_raw = 0.0
        kurt_raw = 0.0
        
    return std_obs, lagmad, skew_raw, kurt_raw, var_signal

def _fit_harm_n(times, mags, P, nharm):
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
            
        for r in range(k):
            vr = vals[r]
            B[r] += y * vr
            for c_idx in range(k):
                A[r][c_idx] += vr * vals[c_idx]
                
    coeffs = [0.0] * k
    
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

def _get_best_period_and_shape(times, mags, errs):
    n = len(mags)
    if n < 5:
        return 0.0, 0.0, 0.0, 0.0
        
    mu_all = sum(mags) / n
    total_var_obs = sum((m - mu_all)**2 for m in mags) / (n - 1)
    
    best_score = -1e9
    best_P = None
    best_amp1 = 0.0
    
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
        
        score = total_var_obs - (chi2 / n)
        
        if score > best_score:
            best_score = score
            best_P = P
            best_amp1 = amp1
            
    if best_P is None:
        return 0.0, 0.0, 0.0, 0.0
        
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
        
        score = total_var_obs - (chi2 / n)
        
        if score > final_best_score:
            final_best_score = score
            final_P = P
            final_amp1 = amp1
            
    res = _fit_harm_n(times, mags, final_P, 2)
    if not res:
        return final_amp1, 0.0, 0.0, final_P
        
    chi2_2h, amps_2h = res
    amp1 = amps_2h[0]
    amp2 = amps_2h[1]
    
    h21 = amp2 / amp1 if amp1 > 1e-4 else 0.0
    
    return final_amp1, amp2, h21, final_P

def extract_features(curve):
    times, mags, errs = curve
    std_obs, lagmad, skew_raw, kurt_raw, var_signal = _basic_stats(mags, errs)
    
    amp1, amp2, h21, period = _get_best_period_and_shape(times, mags, errs)
    
    std_signal = math.sqrt(var_signal) if var_signal > 0 else 0.0
    
    var_noise = sum(e*e for e in errs) / len(errs)
    noise_std = math.sqrt(var_noise) if var_noise > 0 else 1e-9
    snr_ratio = std_signal / noise_std
    
    # Corrected kurtosis: attenuate towards Gaussian (kurt=0) based on SNR
    # When SNR is low, observed kurt is pulled toward 0. 
    # We can estimate the "true" kurt by scaling up if signal dominates.
    # Simple approach: weight shape features by confidence (SNR).
    
    # For RRc vs RRab discrimination:
    # RRc: lower kurt, lower h21, moderate std_signal
    # RRab: higher kurt, higher h21, higher std_signal
    
    return {
        "std_obs": std_obs,
        "std_signal": std_signal,
        "lagmad": lagmad,
        "skew_raw": skew_raw,
        "kurt_raw": kurt_raw,
        "amp1": amp1,
        "h21": h21,
        "snr_ratio": snr_ratio,
        "noise_std": noise_std
    }

FEATURES = [
    "std_signal", 
    "h21", 
    "kurt_raw", 
    "skew_raw", 
    "amp1", 
    "lagmad"
]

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

    # Improved pseudo-labeling: use a combination that better captures RRc
    # RRc have low kurtosis and low h21. But in low SNR, these are noisy.
    # Use std_signal as a secondary discriminator (RRab tend to have higher signal).
    
    n_tr = len(tr_feats)
    n_rrc = int(0.26 * n_tr)
    
    def pseudo_key(f):
        # Lower is more RRc-like: low kurt, low h21, low std_signal (but not too low for very faint)
        # Weight by SNR confidence: if SNR is high, trust shape; if low, rely on amplitude prior
        snr = f["snr_ratio"]
        # Confidence factor: higher SNR means more weight on shape features
        conf = min(1.0, snr / 3.0)  # saturate at SNR=3
        
        kurt_component = f["kurt_raw"]
        h21_component = f["h21"]
        std_component = f["std_signal"]
        
        # Combine: low kurt + low h21 = RRc. Add std as weak signal (RRab have higher std)
        score = conf * (kurt_component + 0.5 * h21_component) + (1 - conf) * std_component
        
        return score

    idx_by_pseudo = sorted(range(n_tr), key=lambda i: pseudo_key(tr_feats[i]))
    
    pseudo_labels = [0] * n_tr
    for i in range(n_rrc):
        pseudo_labels[idx_by_pseudo[i]] = 1

    w, b = fit_logistic(tr_z, pseudo_labels, iters=80, lr=0.3)

    scores = [logistic_p(z, w, b) for z in te_z]
    
    # Post-processing: adjust scores based on SNR reliability
    final_scores = []
    for i, score in enumerate(scores):
        snr = te_feats[i]["snr_ratio"]
        if snr < 1.0:
            # Very low SNR: shrink towards mean (less confident)
            final_score = 0.5 * score + 0.5 * 0.26  # prior is ~26% RRc
        elif snr < 2.0:
            final_score = 0.75 * score + 0.25 * 0.26
        else:
            final_score = score
        final_scores.append(final_score)
    
    order = sorted(range(len(final_scores)), key=lambda i: (-final_scores[i], i))
    return order
