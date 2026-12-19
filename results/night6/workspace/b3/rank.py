import math

def rank(train_curves, test_curves):
    """
    Rank RR Lyrae light curves by likelihood of being First Overtone (RRc).
    
    Strategy:
    1. Extract robust features: Kurtosis, Std, Lag-MAD, Skewness, and Period-Fit Shape (h21, amp).
    2. Use Semi-Supervised Learning (Self-Training):
       - Initial pseudo-labels based on low kurtosis (strongest single predictor).
       - Train logistic regression to learn optimal combination of features.
       - Refine labels using high-confidence predictions from the model on the full dataset (Train+Test) to reduce noise and leverage test structure.
    3. Rank by probability.
    
    Key Insight: Kurtosis is the dominant signal (AP ~0.878 alone). The combination with shape features (h21) and amplitude helps resolve ambiguities, especially for noisy or aliased curves.
    """

    # --- Feature Extraction Helpers ---

    def _basic_stats(mags):
        n = len(mags)
        if n < 2:
            return 0.0, 0.0, 0.0, 0.0
        
        mu = sum(mags) / n
        var = sum((m - mu) ** 2 for m in mags) / (n - 1)
        std = math.sqrt(var) if var > 0 else 0.0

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

    def _fit_harmonics_fast(times, mags, P, num_harm=2):
        """Fit y = a0 + sum(a_k cos(k wt) + b_k sin(k wt)). Returns RSS and amplitudes."""
        n = len(mags)
        if n < 3:
            return None

        omega = 2.0 * math.pi / P
        
        # Prepare design matrix sums for normal equations
        num_params = 1 + 2 * num_harm
        
        A = [[0.0] * num_params for _ in range(num_params)]
        B = [0.0] * num_params
        
        for i in range(n):
            t = times[i]
            y = mags[i]
            
            ph = omega * t
            vals = [1.0]
            for k in range(1, num_harm + 1):
                p = k * ph
                vals.append(math.cos(p))
                vals.append(math.sin(p))
                
            for r in range(num_params):
                B[r] += y * vals[r]
                for c in range(num_params):
                    A[r][c] += vals[r] * vals[c]
                    
        # Solve linear system Ax = B via Gaussian Elimination with partial pivoting
        coeffs = [0.0] * num_params
        M = [row[:] for row in A]
        V = B[:]
        
        try:
            for col in range(num_params):
                # Pivot
                max_r = col
                max_val = abs(M[col][col])
                for r in range(col + 1, num_params):
                    if abs(M[r][col]) > max_val:
                        max_val = abs(M[r][col])
                        max_r = r
                
                if max_val < 1e-10:
                    return None # Singular matrix
                
                if max_r != col:
                    M[col], M[max_r] = M[max_r], M[col]
                    V[col], V[max_r] = V[max_r], V[col]
                
                for r in range(col + 1, num_params):
                    factor = M[r][col] / M[col][col]
                    if abs(factor) > 0:
                        for c in range(col, num_params):
                            M[r][c] -= factor * M[col][c]
                        V[r] -= factor * V[col]
            
            # Back substitution
            for r in reversed(range(num_params)):
                s = V[r]
                for c in range(r + 1, num_params):
                    s -= M[r][c] * coeffs[c]
                coeffs[r] = s / M[r][r]
                
        except Exception:
            return None

        # Calculate Residual Sum of Squares (RSS)
        rss = 0.0
        for i in range(n):
            t = times[i]
            y = mags[i]
            ph = omega * t
            
            pred = coeffs[0]
            for k in range(1, num_harm + 1):
                p = k * ph
                pred += coeffs[2*k-1] * math.cos(p) + coeffs[2*k] * math.sin(p)
            
            diff = y - pred
            rss += diff * diff
            
        # Extract Amplitudes
        amps = []
        for k in range(1, num_harm + 1):
            ac = coeffs[2*k-1]
            as_ = coeffs[2*k]
            amp = math.sqrt(ac*ac + as_*as_)
            amps.append(amp)
            
        return rss, amps

    def _get_best_period_and_shape(times, mags):
        """Search period grid to find best fit, then extract features."""
        n = len(mags)
        if n < 5:
            return 0.0, 0.0, 0.0

        total_var = sum((m - sum(mags)/n)**2 for m in mags) / (n - 1)
        
        best_score = -1e9
        best_P = None
        best_rss = 1e9
        best_amps = [0.0, 0.0]

        # Period Grid: RR Lyrae F/O modes are typically 0.2-0.7d. 
        P_lo, P_hi = 0.190, 0.735
        
        # Coarse Search Step
        step_coarse = 0.0100
        nsteps_coarse = int((P_hi - P_lo) / step_coarse) + 1
        
        for k in range(nsteps_coarse):
            P = P_lo + step_coarse * k
            if P > P_hi: break
            
            res = _fit_harmonics_fast(times, mags, P, num_harm=2)
            if not res: continue
            
            rss, amps = res
            
            # Score: Maximize variance explained (Minimize RSS)
            score = -rss
            
            if score > best_score:
                best_score = score
                best_P = P
                best_rss = rss
                best_amps = amps
                
        if best_P is None:
            return 0.0, 0.0, 0.0

        # Local Refinement of Period
        plo = max(P_lo, best_P - 0.015)
        phi = min(P_hi, best_P + 0.015)
        step_fine = 0.0010
        
        final_best_score = best_score
        final_P = best_P
        final_rss = best_rss
        final_amps = best_amps

        nsteps_fine = int((phi - plo) / step_fine) + 1
        for k in range(nsteps_fine):
            P = plo + step_fine * k
            if P > phi: break
            
            res = _fit_harmonics_fast(times, mags, P, num_harm=2)
            if not res: continue
            
            rss, amps = res
            score = -rss
            
            if score > final_best_score:
                final_best_score = score
                final_P = P
                final_rss = rss
                final_amps = amps

        amp1 = final_amps[0] if len(final_amps) > 0 else 0.0
        amp2 = final_amps[1] if len(final_amps) > 1 else 0.0
        
        h21 = amp2 / amp1 if amp1 > 1e-4 else 0.0
        
        return amp1, amp2, h21

    def extract_features(curve):
        times, mags, errs = curve
        
        std, lagmad, skew, kurt = _basic_stats(mags)
        amp1, amp2, h21 = _get_best_period_and_shape(times, mags)
        
        # Derived features
        # ratio_amp_std: How much of the variation is explained by the periodic model?
        amp_ratio = (amp1 / std) if std > 1e-6 else 0.0
        
        return {
            "kurt": kurt,
            "std": std,
            "skew": skew,
            "lagmad": lagmad,
            "amp1": amp1,
            "h21": h21,
            "amp_ratio": amp_ratio
        }

    # --- Learning Pipeline ---

    FEATURES = ["kurt", "std", "skew", "lagmad", "amp1", "h21", "amp_ratio"]
    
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
        if lin > 20: return 1.0
        if lin < -20: return 0.0
        return 1.0 / (1.0 + math.exp(-lin))

    def fit_logistic(zvecs, labels, iters=80, lr=0.3):
        nf = len(FEATURES)
        w = [0.0] * nf
        b = 0.0
        n = len(zvecs)
        if n == 0: return w, b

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

    # 1. Extract Features
    tr_feats = [extract_features(c) for c in train_curves]
    te_feats = [extract_features(c) for c in test_curves]
    
    all_feats = tr_feats + te_feats
    mu, sd = standardize(all_feats)
    
    tr_z = [zscore(f, mu, sd) for f in tr_feats]
    te_z = [zscore(f, mu, sd) for f in te_feats]
    
    # 2. Initial Pseudo-Labeling (Seed with Kurtosis)
    # Feedback: Kurt^ (ascending kurt -> RRc) has AP 0.878. 
    n_tr = len(tr_feats)
    n_rrc_est = int(0.26 * n_tr) 
    
    idx_by_kurt = sorted(range(n_tr), key=lambda i: tr_feats[i]["kurt"])
    
    pseudo_labels = [0] * n_tr
    for i in range(n_rrc_est):
        pseudo_labels[idx_by_kurt[i]] = 1
        
    # 3. Train Initial Model
    w, b = fit_logistic(tr_z, pseudo_labels, iters=80, lr=0.3)
    
    # 4. Self-Training / EM Refinement
    all_z = tr_z + te_z
    
    probs_all = [logistic_p(z, w, b) for z in all_z]
    
    refined_z = []
    refined_labels = []
    
    HIGH_THRESH = 0.85
    LOW_THRESH = 0.15
    
    for i, p in enumerate(probs_all):
        if p > HIGH_THRESH:
            refined_z.append(all_z[i])
            refined_labels.append(1)
        elif p < LOW_THRESH:
            refined_z.append(all_z[i])
            refined_labels.append(0)
            
    if len(refined_z) > 50:
        w2, b2 = fit_logistic(refined_z, refined_labels, iters=80, lr=0.3)
        
        # Blend weights
        w_final = [(wi + wi2) / 2.0 for wi, wi2 in zip(w, w2)]
        b_final = (b + b2) / 2.0
    else:
        w_final = w
        b_final = b

    # 5. Final Scoring
    
    test_scores = []
    for i, z in enumerate(te_z):
        p = logistic_p(z, w_final, b_final)
        test_scores.append(p)
        
    order = sorted(range(len(test_scores)), key=lambda i: (-test_scores[i], i))
    
    return order
