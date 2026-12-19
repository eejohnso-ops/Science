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
        cph = [math.cos(p) for p in phases]
        sph = [math.sin(p) for p in phases]
        
        # Weighted least squares fit: m = a + b cos + c sin
        w = [1.0 / max(e, 0.01)**2 for e in errs] if errs else [1.0]*n
        
        tw = sum(w)
        if tw <= EPS:
            return 0.0
            
        wm = sum(wi * mi for wi, mi in zip(w, mags)) / tw
        
        # Center data by weighted mean for stability? No, solve full system.
        # Matrix elements
        a00 = tw
        a01 = sum(wi * c for wi, c in zip(w, cph))
        a02 = sum(wi * s for wi, s in zip(w, sph))
        
        a10 = a01
        a11 = sum(wi * c * c for wi, c in zip(w, cph))
        a12 = sum(wi * c * s for wi, c, s in zip(w, cph, sph))
        
        a20 = a02
        a21 = a12
        a22 = sum(wi * s * s for wi, s in zip(w, sph))
        
        b0 = sum(wi * m for wi, m in zip(w, mags))
        b1 = sum(wi * c * m for wi, c, m in zip(w, cph, mags))
        b2 = sum(wi * s * m for wi, s, m in zip(w, sph, mags))
        
        # Solve 3x3 system Ax=b using Cramer's rule or simple elimination
        det = a00 * (a11 * a22 - a12 * a21) - a01 * (a10 * a22 - a12 * a20) + a02 * (a10 * a21 - a11 * a20)
        if abs(det) < EPS:
            return 0.0
            
        da = b0 * (a11 * a22 - a12 * a21) - a01 * (b1 * a22 - a12 * b2) + a02 * (b1 * a21 - a11 * b2)
        db = a00 * (b1 * a22 - a12 * b2) - b0 * (a10 * a22 - a12 * a20) + a02 * (a10 * b2 - b1 * a20)
        dc = a00 * (a11 * b2 - b1 * a21) - a01 * (a10 * b2 - b1 * a20) + b0 * (a10 * a21 - a11 * a20)
        
        A = da / det
        B = db / det
        C = dc / det
        
        # Calculate weighted R^2 or chi2 reduction
        pred = [A + B * cp + C * sp for cp, sp in zip(cph, sph)]
        
        ss_res = sum(wi * (mi - pi)**2 for wi, mi, pi in zip(w, mags, pred))
        ss_tot = sum(wi * (mi - wm)**2 for wi, mi in zip(w, mags))
        
        if ss_tot <= EPS:
            return 0.0
            
        r2 = 1.0 - ss_res / ss_tot
        
        amp = math.sqrt(B * B + C * C)
        err_rms = math.sqrt(sum(e*e for e in errs)/len(errs)) if errs else 1.0
        if err_rms <= EPS:
            err_rms = 1e-3
            
        amp_over_noise = amp / max(err_rms, 1e-3)
        
        # Penalize low amplitude fits that might be noise-driven if R2 is high but Amp small?
        # Actually RRc has distinct sinusoidal shape. High R2 with reasonable Amp is key.
        return r2 * min(1.0, amp_over_noise / 5.0 + 0.5)

    def multi_harmonic_periodogram_score(times: List[float], mags: List[float], errs: List[float], period: float) -> float:
        n = len(mags)
        if n < 4 or period <= EPS:
            return -1e9
            
        w = [1.0 / max(e, 0.01)**2 for e in errs] if errs else [1.0]*n
        tw = sum(w)
        if tw <= EPS:
            return -1e9
            
        phases = [(2 * math.pi * t / period) for t in times]
        
        # Basis: 1, cos, sin, cos2, sin2
        # Compute reduction in weighted chi-square for 1-harmonic and 2-harmonic models vs mean
        
        wm = sum(wi * mi for wi, mi in zip(w, mags)) / tw
        y = [mi - wm for mi in mags]
        
        def get_power(basis_c, basis_s):
            # Solve 2x2 for b1, b2 minimizing sum w(y - b1 c - b2 s)^2
            wc = sum(wi * cv for wi, cv in zip(w, basis_c))
            ws = sum(wi * sv for wi, sv in zip(w, basis_s))
            cc = sum(wi * cv * cv for wi, cv in zip(w, basis_c))
            ss = sum(wi * sv * sv for wi, sv in zip(w, basis_s))
            cs = sum(wi * cv * sv for wi, cv, sv in zip(w, basis_c, basis_s))
            
            cm = sum(wi * cv * yi for wi, cv, yi in zip(w, basis_c, y))
            sm = sum(wi * sv * yi for wi, sv, yi in zip(w, basis_s, y))
            
            det = cc * ss - cs * cs
            if abs(det) < EPS:
                return 0.0
                
            b1 = (cm * ss - sm * cs) / det
            b2 = (cc * sm - cs * cm) / det
            
            # Reduction in chi2 approx b1*cm + b2*sm
            red = b1 * cm + b2 * sm
            return max(0.0, red)
            
        c1 = [math.cos(p) for p in phases]
        s1 = [math.sin(p) for p in phases]
        c2 = [math.cos(2*p) for p in phases]
        s2 = [math.sin(2*p) for p in phases]
        
        p1 = get_power(c1, s1)
        p2 = get_power(c2, s2)
        
        return p1 + p2

    def estimate_period(times: List[float], mags: List[float], errs: List[float]) -> float:
        if not times or len(times) < 4:
            return 0.45
            
        pmin = 0.19
        pmax = 0.72
        ncand = 600
        logpmin = math.log(pmin)
        logpmax = math.log(pmax)
        
        best_p = 0.45
        best_s = -1e18
        
        for i in range(ncand):
            p = math.exp(logpmin + (logpmax - logpmin) * (i / (ncand - 1)))
            s = multi_harmonic_periodogram_score(times, mags, errs, p)
            if s > best_s:
                best_s = s
                best_p = p
                
        # Refine
        lo = best_p * 0.96
        hi = best_p * 1.04
        ncand2 = 50
        for i in range(ncand2):
            p = lo + (hi - lo) * (i / (ncand2 - 1))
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
        n = len(mags)
        
        stdm = safe_std(mags)
        lm = lag_mad(mags)
        sk = skewness(mags)
        ku = kurtosis(mags)
        med_err = median(errs) if errs else 1.0
        
        p = estimate_period(times, mags, errs)
        phases = fold_phases(times, p)
        
        # Sinusoidality metric at best period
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

    # Compute features for all curves (train + test) to calibrate normalization robustly
    all_feats = []
    all_feats.extend(curve_features(c) for c in train_curves)
    all_feats.extend(curve_features(c) for c in test_curves)
    
    # We only need to score the test curves, but we used train for calibration stats above.
    # Extract just test features from the end of all_feats? 
    # Actually curve_features was called on train then test.
    # Let's re-compute or slice carefully. 
    # Since all_feats has 1239 + 1239 items, last 1239 are test.
    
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
        # RRc indicators:
        # 1. High sinusoidality (r2_sin) -> Positive weight
        # 2. Low absolute skewness -> Negative weight on abs(skew)
        # 3. Lower amplitude relative to noise? -> Negative weight on amp_noise
        # 4. Period: RRc often shorter than RRab in Gaia sample? -> Negative weight on period
        
        z_r2 = zscore(feat, 'r2_sin')
        z_sk_abs = -abs(zscore(feat, 'skew_raw'))
        z_kurt = -zscore(feat, 'kurt_raw') 
        z_amp = -zscore(feat, 'amp_noise')
        
        # Period normalization: 0.45 is roughly center. RRc ~0.3-0.5, RRab ~0.4-0.7
        # Let's use a simple linear penalty for large periods
        z_per = -(feat['period'] - 0.45) * 2.0
        
        s = (1.8 * z_r2 + 1.2 * z_sk_abs + 0.3 * z_kurt + 0.9 * z_amp + 0.3 * z_per)
        return s

    scored = [(score(f), i) for i, f in enumerate(test_feats)]
    scored.sort(key=lambda x: (-x[0], x[1]))
    
    return [i for _, i in scored]
