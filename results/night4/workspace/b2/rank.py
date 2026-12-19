import math
import statistics
from typing import List, Dict, Tuple

def rank(train_curves: List[List[List[float]]], test_curves: List[List[List[float]]]) -> List[int]:
    EPS = 1e-12

    def safe_std(vals: List[float]) -> float:
        if len(vals) < 2:
            return 0.0
        m = statistics.fmean(vals)
        s = math.sqrt(sum((v - m) * (v - m) for v in vals) / (len(vals) - 1))
        return s

    def median(vals: List[float]) -> float:
        if not vals:
            return 0.0
        sv = sorted(vals)
        n = len(sv)
        if n % 2 == 1:
            return sv[n // 2]
        return 0.5 * (sv[n // 2 - 1] + sv[n // 2])

    def mad(vals: List[float]) -> float:
        if not vals:
            return 0.0
        med = median(vals)
        dev = [abs(v - med) for v in vals]
        return median(dev) * 1.4826

    def skewness(vals: List[float]) -> float:
        n = len(vals)
        if n < 3:
            return 0.0
        m = statistics.fmean(vals)
        s = safe_std(vals)
        if s <= EPS:
            return 0.0
        sumcubed = sum((v - m) ** 3 for v in vals)
        g1 = (n / ((n - 1) * (n - 2))) * (sumcubed / (s ** 3)) if s > EPS else 0.0
        return g1

    def kurtosis(vals: List[float]) -> float:
        n = len(vals)
        if n < 4:
            return 0.0
        m = statistics.fmean(vals)
        s = safe_std(vals)
        if s <= EPS:
            return 0.0
        sumfourth = sum((v - m) ** 4 for v in vals)
        g2 = ((n * (n + 1)) / ((n - 1) * (n - 2) * (n - 3))) * (sumfourth / (s ** 4)) \
             - (3 * (n - 1) * (n - 1)) / ((n - 2) * (n - 3))
        return g2

    def lag_mad(vals: List[float]) -> float:
        if len(vals) < 2:
            return 0.0
        diffs = [abs(vals[i] - vals[i - 1]) for i in range(1, len(vals))]
        return median(diffs) * 1.4826

    def sinusoidality_at_phases(phases: List[float], mags: List[float], errs: List[float]) -> float:
        n = len(mags)
        if n < 3:
            return 0.0
        
        # Simple unweighted fit for speed and robustness given noise handling complexity
        cph = [math.cos(p) for p in phases]
        sph = [math.sin(p) for p in phases]
        
        mean_m = statistics.fmean(mags)
        sum_c = sum(cph)
        sum_s = sum(sph)
        sum_cc = sum(c * c for c in cph)
        sum_ss = sum(s * s for s in sph)
        sum_cs = sum(c * s for c, s in zip(cph, sph))
        sum_cm = sum(c * m for c, m in zip(cph, mags))
        sum_sm = sum(s * m for s, m in zip(sph, mags))
        
        a00 = float(n); a01 = sum_c; a02 = sum_s
        a10 = sum_c; a11 = sum_cc; a12 = sum_cs
        a20 = sum_s; a21 = sum_cs; a22 = sum_ss
        b0 = sum(mags); b1 = sum_cm; b2 = sum_sm
        
        det = a00 * (a11 * a22 - a12 * a21) - a01 * (a10 * a22 - a12 * a20) + a02 * (a10 * a21 - a11 * a20)
        if abs(det) < EPS:
            return 0.0
            
        da = b0 * (a11 * a22 - a12 * a21) - a01 * (b1 * a22 - a12 * b2) + a02 * (b1 * a21 - a11 * b2)
        db = a00 * (b1 * a22 - a12 * b2) - b0 * (a10 * a22 - a12 * a20) + a02 * (a10 * b2 - b1 * a20)
        dc = a00 * (a11 * b2 - b1 * a21) - a01 * (a10 * b2 - b1 * a20) + b0 * (a10 * a21 - a11 * a20)
        
        A = da / det; B = db / det; C = dc / det
        
        pred = [A + B * cp + C * sp for cp, sp in zip(cph, sph)]
        ss_res = sum((m - p) ** 2 for m, p in zip(mags, pred))
        ss_tot = sum((m - mean_m) ** 2 for m in mags)
        
        if ss_tot <= EPS:
            return 0.0
            
        r2 = 1.0 - ss_res / ss_tot
        
        amp = math.sqrt(B * B + C * C)
        err_rms = math.sqrt(sum(e*e for e in errs)/len(errs)) if errs else 1.0
        if err_rms <= EPS:
            err_rms = 1e-3
            
        amp_over_noise = amp / max(err_rms, 1e-3)
        
        return r2 * min(1.0, amp_over_noise / 5.0 + 0.5)

    def multi_harmonic_periodogram_score(times: List[float], mags: List[float], errs: List[float], period: float) -> float:
        n = len(mags)
        if n < 4 or period <= EPS:
            return -1e9
            
        # Unweighted for speed
        wm = statistics.fmean(mags)
        y = [mi - wm for mi in mags]
        
        phases = [(2 * math.pi * t / period) for t in times]
        c1 = [math.cos(p) for p in phases]
        s1 = [math.sin(p) for p in phases]
        c2 = [math.cos(2*p) for p in phases]
        s2 = [math.sin(2*p) for p in phases]
        
        def get_power(basis_c, basis_s):
            cc = sum(cv * cv for cv in basis_c)
            ss = sum(sv * sv for sv in basis_s)
            cs = sum(cv * sv for cv, sv in zip(basis_c, basis_s))
            
            cm = sum(cv * yi for cv, yi in zip(basis_c, y))
            sm = sum(sv * yi for sv, yi in zip(basis_s, y))
            
            det = cc * ss - cs * cs
            if abs(det) < EPS:
                return 0.0
                
            b1 = (cm * ss - sm * cs) / det
            b2 = (cc * sm - cs * cm) / det
            
            red = b1 * cm + b2 * sm
            return max(0.0, red)
            
        p1 = get_power(c1, s1)
        p2 = get_power(c2, s2)
        
        return p1 + p2

    def estimate_period(times: List[float], mags: List[float], errs: List[float]) -> float:
        if not times or len(times) < 4:
            return 0.45
            
        # Coarse grid to save time
        pmin = 0.20
        pmax = 0.70
        ncand = 150
        
        best_p = 0.45
        best_s = -1e18
        
        for i in range(ncand):
            # Linear spacing is fine for coarse search
            p = pmin + (pmax - pmin) * (i / (ncand - 1))
            s = multi_harmonic_periodogram_score(times, mags, errs, p)
            if s > best_s:
                best_s = s
                best_p = p
                
        return best_p

    def fold_phases(times: List[float], period: float) -> List[float]:
        ph = []
        for t in times:
            x = (t / period) - math.floor(t / period)
            ph.append(x * 2 * math.pi)
        return ph

    def curve_features(curve: List[List[float]]) -> Dict[str, float]:
        times, mags, errs = curve[0], curve[1], curve[2]
        
        stdm = safe_std(mags)
        lm = lag_mad(mags)
        sk = skewness(mags)
        ku = kurtosis(mags)
        med_err = median(errs) if errs else 1.0
        
        p = estimate_period(times, mags, errs)
        phases = fold_phases(times, p)
        
        r2_sin = sinusoidality_at_phases(phases, mags, errs)
        
        amp_over_noise = stdm / max(med_err, 0.01)
        
        return {
            'std': stdm,
            'lagmad': lm,
            'skew_raw': sk,
            'kurt_raw': ku,
            'period': p,
            'r2_sin': r2_sin,
            'amp_noise': amp_over_noise,
        }

    # Compute features for all curves to calibrate normalization robustly
    all_feats = []
    all_feats.extend(curve_features(c) for c in train_curves)
    all_feats.extend(curve_features(c) for c in test_curves)
    
    n_train = len(train_curves)
    test_feats = all_feats[n_train:]
    
    def robust_col(name: str) -> Tuple[float, float]:
        vals = [f[name] for f in all_feats]
        med = median(vals)
        madv = mad(vals)
        if madv <= EPS:
            madv = max(safe_std(vals), 1e-3)
        return med, madv

    cols = ['std', 'lagmad', 'skew_raw', 'kurt_raw', 'r2_sin', 'amp_noise', 'period']
    norms = {c: robust_col(c) for c in cols}

    def zscore(feat: Dict[str, float], col: str) -> float:
        med, madv = norms[col]
        return (feat[col] - med) / max(madv, EPS)

    def score(feat: Dict[str, float]) -> float:
        # RRc: High Sinusoidality, Low Skew Abs, Lower Amp/Noise, Shorter Period
        
        z_r2 = zscore(feat, 'r2_sin')
        z_sk_abs = -abs(zscore(feat, 'skew_raw'))
        z_kurt = -zscore(feat, 'kurt_raw') 
        z_amp = -zscore(feat, 'amp_noise')
        
        # Period: RRc tends to be shorter (0.2-0.5) vs RRab (0.4-0.7)
        # Use a gentle penalty for long periods
        z_per = -(feat['period'] - 0.45) * 1.5
        
        s = (1.8 * z_r2 + 1.2 * z_sk_abs + 0.3 * z_kurt + 0.9 * z_amp + 0.3 * z_per)
        return s

    scored = [(score(f), i) for i, f in enumerate(test_feats)]
    scored.sort(key=lambda x: (-x[0], x[1]))
    
    return [i for _, i in scored]
