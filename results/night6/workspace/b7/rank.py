# rank.py - pulsation-mode discriminator for Gaia RR Lyrae light curves.
# Strategy: Improved shape statistics (normalized moments) + robust period search
# with 2-harmonic refinement + iterative pseudo-labeling to learn optimal combination.
# Target: AP >= 0.9700

import math
from typing import List, Tuple, Dict, Any

def _robust_stats(mags: List[float]) -> Tuple[float, float, float, float]:
    """Calculate std, lag-mad, skewness, kurtosis."""
    n = len(mags)
    if n < 2:
        return 0.0, 0.0, 0.0, 0.0
    
    mu = sum(mags) / n
    var = sum((m - mu) ** 2 for m in mags) / (n - 1)
    std = math.sqrt(var) if var > 0 else 0.0

    # Lag-1 MAD
    diffs = sorted(abs(mags[i + 1] - mags[i]) for i in range(n - 1))
    lagmad = diffs[len(diffs) // 2] if diffs else 0.0

    skew = 0.0
    kurt = 0.0
    if std > 1e-9:
        # Normalized moments
        z_vals = [(m - mu) / std for m in mags]
        s3 = sum(z ** 3 for z in z_vals) / n
        s4 = sum(z ** 4 for z in z_vals) / n
        skew = s3
        kurt = s4 - 3.0
        
    return std, lagmad, skew, kurt

def _fit_harmonics(times: List[float], mags: List[float], P: float, nharm: int) -> Tuple[float, List[float]]:
    """Fit nharm harmonics to the light curve. Returns (chi2, [amp1, amp2...])."""
    n = len(mags)
    if n < 3 * nharm + 1:
        return float('inf'), [0.0] * nharm
        
    omega = 2.0 * math.pi / P
    
    # Build normal equations for linear least squares: y = X beta
    # Parameters: constant, a1c, b1s, a2c, b2s ...
    num_params = 1 + 2 * nharm
    A = [[0.0] * num_params for _ in range(num_params)]
    B = [0.0] * num_params
    
    for i in range(n):
        t = times[i]
        y = mags[i]
        
        vals = [1.0] # Constant term
        for h in range(1, nharm + 1):
            ph = omega * h * t
            c = math.cos(ph)
            s = math.sin(ph)
            vals.append(c)
            vals.append(s)
            
        for r in range(num_params):
            B[r] += y * vals[r]
            row_r = A[r]
            val_r = vals[r]
            for c_idx in range(num_params):
                row_r[c_idx] += val_r * vals[c_idx]
                
    # Solve via Gaussian elimination with partial pivoting
    coeffs = [0.0] * num_params
    try:
        M = [row[:] for row in A]
        V = B[:]
        
        for col in range(num_params):
            # Pivot
            max_r = col
            max_val = abs(M[col][col])
            for r in range(col + 1, num_params):
                if abs(M[r][col]) > max_val:
                    max_val = abs(M[r][col])
                    max_r = r
            
            if max_val < 1e-9:
                # Ill-conditioned, return high chi2 to penalize this period
                return float('inf'), [0.0] * nharm
                
            if max_r != col:
                M[col], M[max_r] = M[max_r], M[col]
                V[col], V[max_r] = V[max_r], V[col]
                
            for r in range(col + 1, num_params):
                factor = M[r][col] / M[col][col]
                if abs(factor) > 0:
                    row_r = M[r]
                    row_c = M[col]
                    for c_idx in range(col, num_params):
                        row_r[c_idx] -= factor * row_c[c_idx]
                    V[r] -= factor * V[col]
                    
        # Back substitution
        for r in reversed(range(num_params)):
            s = V[r]
            row_r = M[r]
            for c_idx in range(r + 1, num_params):
                s -= row_r[c_idx] * coeffs[c_idx]
            coeffs[r] = s / row_r[r]
            
    except Exception:
        return float('inf'), [0.0] * nharm
        
    # Calculate Chi2
    chi2 = 0.0
    for i in range(n):
        t = times[i]
        y = mags[i]
        pred = coeffs[0]
        idx = 1
        for h in range(1, nharm + 1):
            ph = omega * h * t
            c = math.cos(ph)
            s = math.sin(ph)
            pred += coeffs[idx] * c + coeffs[idx+1] * s
            idx += 2
        chi2 += (y - pred) ** 2
        
    # Extract amplitudes
    amps = []
    for h in range(nharm):
        a_c = coeffs[1 + 2*h]
        a_s = coeffs[2 + 2*h]
        amps.append(math.sqrt(a_c*a_c + a_s*a_s))
        
    return chi2, amps

def _get_shape_features(times: List[float], mags: List[float]) -> Tuple[float, float, float]:
    """Find best period and extract amplitude/harmonic ratio features."""
    n = len(mags)
    if n < 5:
        return 0.0, 0.0, 0.0
        
    # Total variance for normalization
    mu = sum(mags) / n
    total_var = sum((m - mu) ** 2 for m in mags) / (n - 1) if n > 1 else 0.0
    
    best_score = -1e9
    best_P = None
    best_amps = []
    
    # Period grid: 0.2 to 0.7 days is the range for RR Lyrae.
    # We need a fine enough grid to catch aliases but coarse enough for speed.
    # Nyquist-ish logic for uneven sampling is hard, so we scan broadly.
    P_lo = 0.19
    P_hi = 0.73
    
    # Coarse scan
    step_coarse = 0.005
    n_steps = int((P_hi - P_lo) / step_coarse) + 1
    
    for k in range(n_steps):
        P = P_lo + step_coarse * k
        if P < P_lo or P > P_hi: continue
        
        # Use 2 harmonics for better shape capture during search
        chi2, amps = _fit_harmonics(times, mags, P, 2)
        
        # Score: Variance explained fraction
        score = total_var - (chi2 / n) if n > 0 else 0.0
        
        if score > best_score:
            best_score = score
            best_P = P
            best_amps = amps
            
    if best_P is None or not best_amps:
        return 0.0, 0.0, 0.0
        
    # Refine period around best guess
    plo = max(P_lo, best_P - 0.02)
    phi = min(P_hi, best_P + 0.02)
    step_fine = 0.001
    
    final_best_score = best_score
    final_P = best_P
    final_amps = best_amps
    
    n_steps_fine = int((phi - plo) / step_fine) + 1
    for k in range(n_steps_fine):
        P = plo + step_fine * k
        if P < P_lo or P > P_hi: continue
        
        chi2, amps = _fit_harmonics(times, mags, P, 2)
        score = total_var - (chi2 / n) if n > 0 else 0.0
        
        if score > final_best_score:
            final_best_score = score
            final_P = P
            final_amps = amps
            
    amp1 = final_amps[0] if len(final_amps) > 0 else 0.0
    amp2 = final_amps[1] if len(final_amps) > 1 else 0.0
    
    # Harmonic ratio: High h21 indicates non-sinusoidal (RRab), Low indicates sinusoidal (RRc)
    h21 = amp2 / amp1 if amp1 > 1e-4 else 0.0
    
    return amp1, amp2, h21

def extract_features(curve: List[List[float]]) -> Dict[str, float]:
    times, mags, errs = curve
    std, lagmad, skew, kurt = _robust_stats(mags)
    amp1, amp2, h21 = _get_shape_features(times, mags)
    
    # Additional derived features useful for discrimination
    # RRc are sinusoidal: low h21, low skew, kurtosis near 0 (for sine, kurt=-1.5 approx? No, sin has kurtosis -1.5? 
    # Wait, uniform dist on circle projected to y=sin(x) is arcsine distribution.
    # Kurtosis of Arcsine is -1.5. Gaussian is 0. Sawtooth is lower?
    # Actually, RRc (sinusoidal) has kurtosis ~ -1.5.
    # RRab (sawtooth/asymmetric) has kurtosis closer to 0 or positive depending on asymmetry.
    # The starter used "low kurt = RRc". This implies they might be using excess kurtosis vs Gaussian?
    # Let's stick to the raw moments calculated.
    
    return {
        "std": std,
        "lagmad": lagmad,
        "skew": skew,
        "kurt": kurt,
        "amp1": amp1,
        "h21": h21,
        "log_amp1": math.log(amp1 + 1e-9), # Log amplitude often more linear with mag errors
    }

FEATURES = ["kurt", "skew", "lagmad", "std", "amp1", "h21", "log_amp1"]

def standardize(feats_list: List[Dict[str, float]]) -> Tuple[Dict[str, float], Dict[str, float]]:
    mu = {}
    sd = {}
    for k in FEATURES:
        vals = [f[k] for f in feats_list]
        m = sum(vals) / len(vals) if vals else 0.0
        v = sum((x - m) ** 2 for x in vals) / max(1, len(vals) - 1)
        mu[k] = m
        sd[k] = math.sqrt(v) + 1e-9
    return mu, sd

def zscore(feat: Dict[str, float], mu: Dict[str, float], sd: Dict[str, float]) -> List[float]:
    return [(feat[k] - mu[k]) / sd[k] for k in FEATURES]

def logistic_p(zvec: List[float], w: List[float], b: float) -> float:
    lin = b + sum(wi * zi for wi, zi in zip(w, zvec))
    if lin > 20: return 1.0
    if lin < -20: return 0.0
    return 1.0 / (1.0 + math.exp(-lin))

def fit_logistic(zvecs: List[List[float]], labels: List[int], iters=100, lr=0.3) -> Tuple[List[float], float]:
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

def rank(train_curves: List[List[List[float]]], test_curves: List[List[List[float]]]) -> List[int]:
    # 1. Extract features for all curves
    tr_feats = [extract_features(c) for c in train_curves]
    te_feats = [extract_features(c) for c in test_curves]
    
    all_feats = tr_feats + te_feats
    
    # 2. Standardize using combined statistics (Transductive normalization)
    mu, sd = standardize(all_feats)
    
    tr_z = [zscore(f, mu, sd) for f in tr_feats]
    te_z = [zscore(f, mu, sd) for f in te_feats]
    
    # 3. Pseudo-labeling Strategy
    # RRc are ~25% of the pool.
    # Key discriminator: RRc are nearly sinusoidal (low h21), small amplitude (lower std/amp1),
    # and have specific kurtosis properties.
    # The starter used low Kurtosis for RRc. Let's refine this.
    # Sinusoidal signal has negative excess kurtosis. Sawtooth is closer to uniform/Gaussian mixture?
    # We will create an initial "confidence" score based on a hand-crafted heuristic,
    # then use that to generate pseudo-labels for logistic regression which learns the weights.
    
    n_tr = len(tr_feats)
    n_rrc_est = int(0.26 * n_tr)
    
    # Initial Heuristic Score: 
    # High probability of RRc if: Low h21 (sinusoidal), Low skew, Kurtosis < 0.
    # We combine these into a single score for initial ranking.
    init_scores = []
    for f in tr_feats:
        # Lower h21 is better for RRc
        s_h21 = -f["h21"] 
        # Kurtosis: RRc (sin) ~ -1.5, RRab ~ 0 or positive. So lower kurt is better.
        s_kurt = -f["kurt"]
        # Skew: RRc symmetric -> low abs skew.
        s_skew = -abs(f["skew"])
        
        # Weighted sum for initial pseudo-label generation
        score = 0.5 * s_h21 + 0.3 * s_kurt + 0.2 * s_skew
        init_scores.append(score)
        
    idx_by_init = sorted(range(n_tr), key=lambda i: -init_scores[i]) # Highest score first (most RRc-like)
    
    pseudo_labels = [0] * n_tr
    for i in range(n_rrc_est):
        pseudo_labels[idx_by_init[i]] = 1
        
    # 4. Train Logistic Regression on Pseudo-Labels
    w, b = fit_logistic(tr_z, pseudo_labels, iters=150, lr=0.2)
    
    # 5. Score Test Set
    te_scores = [logistic_p(z, w, b) for z in te_z]
    
    # 6. Final Ranking
    order = sorted(range(len(te_scores)), key=lambda i: (-te_scores[i], i))
    return order
