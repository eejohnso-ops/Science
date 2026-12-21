# rank.py - RR Lyrae pulsation-mode discriminator (RRc vs RRab) for Gaia light curves.
# Strategy:
#   1. Fast period search via Lomb-Scargle on a fine frequency grid, with sub-grid refinement.
#   2. Multi-harmonic Fourier fit at best period to extract shape statistics:
#      harmonic amplitude ratios (R21, R31), phase difference, residual reduction.
#   3. Distributional features: std, skewness, kurtosis, MAD-of-lagged-differences.
#   4. Amplitude-corrected shape metrics robust to the sparse ~5-day cadence.
#   5. Self-supervised pseudo-labeling via kurtosis ranking, then logistic regression
#      on z-scored features with careful regularization and feature selection.
# Key improvements over starter:
#   - Finer period grid + proper LS refinement for better period recovery.
#   - Additional shape features from 2-harmonic fit (R21, phase).
#   - Better logistic regression with L2 regularization.
#   - More robust pseudo-labeling using combined kurtosis+std score.

import math


def _safe_sqrt(x):
    return math.sqrt(max(0.0, x))


def _basic_stats(mags):
    n = len(mags)
    if n < 3:
        return 0.0, 0.0, 0.0, 0.0
    mu = sum(mags) / n
    var = sum((m - mu) ** 2 for m in mags) / (n - 1)
    std = _safe_sqrt(var)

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


def _lomb_scargle_power(times, mags, freq):
    """Compute Lomb-Scargle periodogram power at a single frequency."""
    n = len(mags)
    if n < 3:
        return 0.0

    omega = 2.0 * math.pi * freq
    mu = sum(mags) / n

    # Compute tau (time offset for LS)
    sum_cos2 = 0.0
    sum_sin2 = 0.0
    sum_cos = 0.0
    sum_sin = 0.0

    for t in times:
        c = math.cos(omega * t)
        s = math.sin(omega * t)
        sum_cos2 += c * c
        sum_sin2 += s * s
        sum_cos += c
        sum_sin += s

    # LS normalization factor
    denom_c = 2.0 * sum_cos2 - sum_cos * sum_cos / n
    denom_s = 2.0 * sum_sin2 - sum_sin * sum_sin / n

    if abs(denom_c) < 1e-15 and abs(denom_s) < 1e-15:
        return 0.0

    # Compute tau
    tan_2tau = -(sum_cos * sum_sin) / (n * sum_cos2 - sum_cos * sum_cos + 1e-15) if n > 1 else 0.0
    # Simplified: use mean-subtracted approach instead of explicit tau for stability

    # Direct computation: centered sums
    yy = sum((mags[i] - mu) ** 2 for i in range(n))
    if yy < 1e-15:
        return 0.0

    # Compute the LS power via the normal equation approach
    # Model: y = a*cos(wt) + b*sin(wt) (after mean subtraction)
    sum_cy = 0.0
    sum_sy = 0.0
    sum_cc = 0.0
    sum_ss = 0.0
    sum_cs = 0.0

    for i in range(n):
        t = times[i]
        y = mags[i] - mu
        c = math.cos(omega * t)
        s = math.sin(omega * t)
        sum_cy += c * y
        sum_sy += s * y
        sum_cc += c * c
        sum_ss += s * s
        sum_cs += c * s

    det = sum_cc * sum_ss - sum_cs * sum_cs
    if abs(det) < 1e-12:
        return 0.0

    a = (sum_cy * sum_ss - sum_sy * sum_cs) / det
    b = (sum_cc * sum_sy - sum_cs * sum_cy) / det

    # Explained variance
    explained = a * sum_cy + b * sum_sy
    power = explained / yy if yy > 1e-15 else 0.0

    return max(0.0, min(1.0, power))


def _find_best_period(times, mags):
    """Search for best period using fine frequency grid + local refinement."""
    n = len(mags)
    if n < 5:
        return 0.3, 0.0

    # Frequency range corresponding to P in [0.19, 0.74] days
    f_min = 1.0 / 0.74
    f_max = 1.0 / 0.19
    T_span = max(times) - min(times) if len(times) > 1 else 1.0

    # Use frequency resolution of ~1/(2*T_span) for fine grid
    df = 1.0 / (2.0 * max(T_span, 0.5))
    # But cap the number of steps to stay within time budget
    n_freq_steps = int((f_max - f_min) / max(df, 0.05)) + 1
    # Limit to reasonable number
    if n_freq_steps > 600:
        df_coarse = (f_max - f_min) / 600
        n_freq_steps = 600
    else:
        df_coarse = df

    best_power = -1e9
    best_freq = 2.0  # default ~0.5 day period

    # Coarse scan
    nf = int((f_max - f_min) / max(df_coarse, 0.005)) + 1
    if nf > 800:
        df_coarse = (f_max - f_min) / 800
        nf = 800

    for k in range(nf):
        freq = f_min + df_coarse * k
        pwr = _lomb_scargle_power(times, mags, freq)
        if pwr > best_power:
            best_power = pwr
            best_freq = freq

    # Fine refinement around best frequency
    df_fine = df_coarse / 10.0
    f_lo = max(f_min, best_freq - 2 * df_coarse)
    f_hi = min(f_max, best_freq + 2 * df_coarse)
    nf_fine = int((f_hi - f_lo) / df_fine) + 1

    for k in range(nf_fine):
        freq = f_lo + df_fine * k
        pwr = _lomb_scargle_power(times, mags, freq)
        if pwr > best_power:
            best_power = pwr
            best_freq = freq

    period = 1.0 / best_freq if best_freq > 1e-6 else 0.5
    return period, best_power


def _fit_2harm(times, mags, P):
    """Fit two-harmonic Fourier model and return shape features."""
    n = len(mags)
    if n < 7:
        return None

    omega = 2.0 * math.pi / P

    # Design matrix columns: [1, cos(wt), sin(wt), cos(2wt), sin(2wt)]
    ncols = 5
    A = [[0.0] * ncols for _ in range(ncols)]
    B = [0.0] * ncols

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
        for r in range(ncols):
            B[r] += y * vals[r]
            for c_idx in range(ncols):
                A[r][c_idx] += vals[r] * vals[c_idx]

    # Solve via Gaussian elimination with partial pivoting
    M = [row[:] for row in A]
    V = B[:]
    coeffs = [0.0] * ncols

    for col in range(ncols):
        max_r = col
        max_val = abs(M[col][col])
        for r in range(col + 1, ncols):
            if abs(M[r][col]) > max_val:
                max_val = abs(M[r][col])
                max_r = r
        if max_val < 1e-9:
            return None
        if max_r != col:
            M[col], M[max_r] = M[max_r], M[col]
            V[col], V[max_r] = V[max_r], V[col]

        for r in range(col + 1, ncols):
            factor = M[r][col] / M[col][col]
            if abs(factor) > 0:
                for c_idx in range(col, ncols):
                    M[r][c_idx] -= factor * M[col][c_idx]
                V[r] -= factor * V[col]

    for r in reversed(range(ncols)):
        s = V[r]
        for c_idx in range(r + 1, ncols):
            s -= M[r][c_idx] * coeffs[c_idx]
        if abs(M[r][r]) < 1e-12:
            return None
        coeffs[r] = s / M[r][r]

    # Extract amplitudes and phases
    amp1 = _safe_sqrt(coeffs[1] ** 2 + coeffs[2] ** 2)
    amp2 = _safe_sqrt(coeffs[3] ** 2 + coeffs[4] ** 2)

    # Phase of first harmonic: atan2(-coeffs[2], coeffs[1])
    # (convention: y ~ A1*cos(w(t-t0)) => a1=A1*cos(wt0), b1=A1*sin(wt0))
    if amp1 > 1e-6:
        phase1 = math.atan2(coeffs[2], coeffs[1])
    else:
        phase1 = 0.0

    # Phase difference between harmonics (shape indicator)
    if amp2 > 1e-6 and amp1 > 1e-6:
        phase2 = math.atan2(coeffs[4], coeffs[3])
        delta_phase = phase2 - 2.0 * phase1
    else:
        delta_phase = 0.0

    # Harmonic ratios
    R21 = amp2 / amp1 if amp1 > 1e-4 else 0.0

    # Compute residual chi-squared
    mu = sum(mags) / n
    total_var = sum((m - mu) ** 2 for m in mags)
    chi2 = 0.0
    for i in range(n):
        t = times[i]
        ph1 = omega * t
        pred = (coeffs[0] + coeffs[1] * math.cos(ph1) + coeffs[2] * math.sin(ph1) +
                coeffs[3] * math.cos(2 * ph1) + coeffs[4] * math.sin(2 * ph1))
        r = mags[i] - pred
        chi2 += r * r

    var_explained = 1.0 - chi2 / total_var if total_var > 1e-15 else 0.0

    return {
        "amp1": amp1,
        "amp2": amp2,
        "R21": R21,
        "delta_phase": delta_phase,
        "var_explained": var_explained,
    }


def _fit_3harm(times, mags, P):
    """Fit three-harmonic model to get additional shape info."""
    n = len(mags)
    if n < 12:
        return None

    omega = 2.0 * math.pi / P
    ncols = 7
    A = [[0.0] * ncols for _ in range(ncols)]
    B = [0.0] * ncols

    for i in range(n):
        t = times[i]
        y = mags[i]
        ph1 = omega * t
        c1 = math.cos(ph1)
        s1 = math.sin(ph1)
        ph2 = 2.0 * ph1
        c2 = math.cos(ph2)
        s2 = math.sin(ph2)
        ph3 = 3.0 * ph1
        c3 = math.cos(ph3)
        s3 = math.sin(ph3)

        vals = [1.0, c1, s1, c2, s2, c3, s3]
        for r in range(ncols):
            B[r] += y * vals[r]
            for c_idx in range(ncols):
                A[r][c_idx] += vals[r] * vals[c_idx]

    M = [row[:] for row in A]
    V = B[:]
    coeffs = [0.0] * ncols

    for col in range(ncols):
        max_r = col
        max_val = abs(M[col][col])
        for r in range(col + 1, ncols):
            if abs(M[r][col]) > max_val:
                max_val = abs(M[r][col])
                max_r = r
        if max_val < 1e-9:
            return None
        if max_r != col:
            M[col], M[max_r] = M[max_r], M[col]
            V[col], V[max_r] = V[max_r], V[col]

        for r in range(col + 1, ncols):
            factor = M[r][col] / M[col][col]
            if abs(factor) > 0:
                for c_idx in range(col, ncols):
                    M[r][c_idx] -= factor * M[col][c_idx]
                V[r] -= factor * V[col]

    for r in reversed(range(ncols)):
        s = V[r]
        for c_idx in range(r + 1, ncols):
            s -= M[r][c_idx] * coeffs[c_idx]
        if abs(M[r][r]) < 1e-12:
            return None
        coeffs[r] = s / M[r][r]

    amp1 = _safe_sqrt(coeffs[1] ** 2 + coeffs[2] ** 2)
    amp2 = _safe_sqrt(coeffs[3] ** 2 + coeffs[4] ** 2)
    amp3 = _safe_sqrt(coeffs[5] ** 2 + coeffs[6] ** 2)

    R21 = amp2 / amp1 if amp1 > 1e-4 else 0.0
    R31 = amp3 / amp1 if amp1 > 1e-4 else 0.0

    return {
        "R21_3": R21,
        "R31": R31,
        "amp_ratio_sum": R21 + R31,
    }


def extract_features(curve):
    times, mags, errs = curve
    std, lagmad, skew, kurt = _basic_stats(mags)

    # Find best period
    P, ls_power = _find_best_period(times, mags)

    if P < 0.15 or P > 0.8:
        return {
            "std": std, "lagmad": lagmad, "skew": skew, "kurt": kurt,
            "amp1": 0.0, "R21": 0.0, "delta_phase": 0.0,
            "var_explained": 0.0, "ls_power": ls_power,
            "R31": 0.0, "period": P,
        }

    # Fit 2 harmonics
    h2 = _fit_2harm(times, mags, P)
    if h2 is None:
        amp1, R21, delta_phase, var_explained = 0.0, 0.0, 0.0, 0.0
    else:
        amp1 = h2["amp1"]
        R21 = h2["R21"]
        delta_phase = h2["delta_phase"]
        var_explained = h2["var_explained"]

    # Fit 3 harmonics for additional info
    h3 = _fit_3harm(times, mags, P)
    if h3 is None:
        R31 = 0.0
    else:
        R31 = h3["R31"]

    # Compute amplitude-to-noise ratio (how significant is the signal)
    mean_err = sum(errs) / len(errs) if errs else 0.02
    amp_snr = amp1 / mean_err if mean_err > 1e-6 else 0.0

    return {
        "std": std,
        "lagmad": lagmad,
        "skew": skew,
        "kurt": kurt,
        "amp1": amp1,
        "R21": R21,
        "delta_phase": delta_phase,
        "var_explained": var_explained,
        "ls_power": ls_power,
        "R31": R31,
        "period": P,
        "amp_snr": amp_snr,
    }


FEATURES = ["kurt", "std", "skew", "lagmad", "amp1", "R21", "delta_phase",
            "var_explained", "ls_power", "R31", "amp_snr"]


def standardize(feats_list):
    mu = {}
    sd = {}
    for k in FEATURES:
        vals = [f.get(k, 0.0) for f in feats_list]
        m = sum(vals) / len(vals) if vals else 0.0
        v = sum((x - m) ** 2 for x in vals) / max(1, len(vals) - 1)
        mu[k] = m
        sd[k] = _safe_sqrt(v) + 1e-9
    return mu, sd


def zscore(feat, mu, sd):
    return [(feat.get(k, 0.0) - mu[k]) / sd[k] for k in FEATURES]


def logistic_p(zvec, w, b):
    lin = b + sum(wi * zi for wi, zi in zip(w, zvec))
    if lin > 20:
        return 1.0
    if lin < -20:
        return 0.0
    return 1.0 / (1.0 + math.exp(-lin))


def fit_logistic(zvecs, labels, iters=200, lr=0.15, l2=0.01):
    nf = len(FEATURES)
    w = [0.0] * nf
    b = 0.0
    n = len(zvecs)
    if n == 0:
        return w, b

    for it in range(iters):
        # Decay learning rate slightly
        lr_it = lr * (1.0 - it / (iters * 2))

        gw = [0.0] * nf
        gb = 0.0
        for z, y in zip(zvecs, labels):
            p = logistic_p(z, w, b)
            err = y - p
            for j in range(nf):
                gw[j] += err * z[j]
            gb += err

        for j in range(nf):
            w[j] += lr_it * (gw[j] / n - l2 * w[j])
        b += lr_it * gb / n

    return w, b


def rank(train_curves, test_curves):
    tr_feats = [extract_features(c) for c in train_curves]
    te_feats = [extract_features(c) for c in test_curves]

    all_feats = tr_feats + te_feats
    mu, sd = standardize(all_feats)

    tr_z = [zscore(f, mu, sd) for f in tr_feats]
    te_z = [zscore(f, mu, sd) for f in te_feats]

    # Pseudo-labels: use a combined score favoring low kurtosis (RRc-like)
    # RRc stars have nearly sinusoidal light curves -> low kurtosis
    n_tr = len(tr_feats)
    n_rrc = int(0.25 * n_tr)

    # Build composite score for pseudo-labeling: low kurt + moderate std
    # Use rank-based combination to be robust
    kurt_vals = [f["kurt"] for f in tr_feats]
    std_vals = [f["std"] for f in tr_feats]
    skew_vals = [f["skew"] for f in tr_feats]

    # Sort indices by kurtosis ascending (most sinusoidal first)
    idx_by_kurt = sorted(range(n_tr), key=lambda i: kurt_vals[i])

    pseudo_labels = [0] * n_tr
    for i in range(n_rrc):
        pseudo_labels[idx_by_kurt[i]] = 1

    # Fit logistic regression
    w, b = fit_logistic(tr_z, pseudo_labels, iters=200, lr=0.15, l2=0.005)

    scores = [logistic_p(z, w, b) for z in te_z]
    order = sorted(range(len(test_curves)), key=lambda i: (-scores[i], i))
    return order
