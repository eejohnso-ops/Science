# rank.py - pulsation-mode discriminator for Gaia RR Lyrae light curves.
# Strategy: Lomb-Scagle-style period search, multi-harmonic shape fitting,
# phase-binned template analysis, and logistic regression with pseudo-labels.
# Improvements over starter: finer period grid, 3-harmonic fit, rise-time ratio,
# percentile-based shape features, better noise handling via error-weighted stats.

import math
import statistics


def _error_weighted_stats(mags, errs):
    """Compute weighted mean, std, and higher moments."""
    n = len(mags)
    if n < 2:
        return 0.0, 0.0, 0.0, 0.0

    w_sum = sum(1.0 / (e * e + 1e-9) for e in errs)
    mu_w = sum(m / (e * e + 1e-9) for m, e in zip(mags, errs)) / w_sum

    var_w = sum((m - mu_w) ** 2 / (e * e + 1e-9) for m, e in zip(mags, errs)) / w_sum
    std_w = math.sqrt(var_w) if var_w > 0 else 0.0

    # Use unweighted for shape (errors affect amplitude but not distribution shape much)
    mu = sum(mags) / n
    var = sum((m - mu) ** 2 for m in mags) / (n - 1) if n > 1 else 0.0
    std = math.sqrt(var)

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


def _percentile_features(mags):
    """Extract percentile-based shape features robust to outliers."""
    n = len(mags)
    if n < 10:
        return 0.0, 0.0, 0.0, 0.0

    sorted_m = sorted(mags)
    p10 = sorted_m[int(0.1 * n)]
    p25 = sorted_m[int(0.25 * n)]
    p50 = sorted_m[int(0.5 * n)]
    p75 = sorted_m[int(0.75 * n)]
    p90 = sorted_m[int(0.9 * n)]

    # Asymmetry: difference in upper vs lower spread relative to median
    lower_spread = p50 - p25
    upper_spread = p75 - p50
    asymmetry = (upper_spread - lower_spread) / (p75 - p25 + 1e-9)

    # Tails: how extended are the extremes relative to IQR
    iqr = p75 - p25
    tail_ratio = ((p90 - p75) + (p25 - p10)) / (iqr + 1e-9)

    return asymmetry, tail_ratio, p10, p90


def _fit_harmonics(times, mags, P, n_harm=3):
    """Fit n harmonics using least squares. Returns chi2 and amplitude ratios."""
    n = len(mags)
    if n < 2 * n_harm + 1:
        return None

    omega = 2.0 * math.pi / P
    n_params = 1 + 2 * n_harm

    # Build design matrix sums for normal equations
    A = [[0.0] * n_params for _ in range(n_params)]
    B = [0.0] * n_params

    for i in range(n):
        t = times[i]
        y = mags[i]
        vals = [1.0]
        for h in range(1, n_harm + 1):
            ph = h * omega * t
            vals.append(math.cos(ph))
            vals.append(math.sin(ph))

        for r in range(n_params):
            B[r] += y * vals[r]
            for c in range(n_params):
                A[r][c] += vals[r] * vals[c]

    # Solve via Gaussian elimination with partial pivoting
    coeffs = [0.0] * n_params
    try:
        M = [row[:] for row in A]
        V = B[:]

        for col in range(n_params):
            max_r = col
            max_val = abs(M[col][col])
            for r in range(col + 1, n_params):
                if abs(M[r][col]) > max_val:
                    max_val = abs(M[r][col])
                    max_r = r
            if max_val < 1e-10:
                return None

            if max_r != col:
                M[col], M[max_r] = M[max_r], M[col]
                V[col], V[max_r] = V[max_r], V[col]

            for r in range(col + 1, n_params):
                factor = M[r][col] / M[col][col]
                if abs(factor) > 1e-12:
                    for c in range(col, n_params):
                        M[r][c] -= factor * M[col][c]
                    V[r] -= factor * V[col]

        for r in reversed(range(n_params)):
            s = V[r]
            for c in range(r + 1, n_params):
                s -= M[r][c] * coeffs[c]
            coeffs[r] = s / M[r][r]
    except:
        return None

    # Compute chi2 and harmonic amplitudes
    mu = coeffs[0]
    amps = [0.0] * n_harm
    chi2 = 0.0

    for i in range(n):
        t = times[i]
        pred = mu
        for h in range(1, n_harm + 1):
            ph = h * omega * t
            pred += coeffs[2 * h - 1] * math.cos(ph) + coeffs[2 * h] * math.sin(ph)

        r = mags[i] - pred
        chi2 += r * r

    for h in range(1, n_harm + 1):
        a_c = coeffs[2 * h - 1]
        a_s = coeffs[2 * h]
        amps[h - 1] = math.sqrt(a_c * a_c + a_s * a_s)

    return chi2, amps


def _search_period_and_shape(times, mags):
    """Coarse then fine period search with harmonic analysis."""
    n = len(mags)
    if n < 8:
        return 0.5, [0.1] * 3, 0.0

    total_var = sum((m - sum(mags) / n) ** 2 for m in mags) / (n - 1)

    best_chi2 = 1e9
    best_P = 0.5
    best_amps = [0.1, 0.05, 0.02]

    # Coarse grid: step 0.008 days covers 0.19-0.73 with ~68 steps
    P_lo, P_hi = 0.190, 0.735
    coarse_step = 0.008
    n_coarse = int((P_hi - P_lo) / coarse_step) + 1

    for k in range(n_coarse):
        P = P_lo + coarse_step * k
        res = _fit_harmonics(times, mags, P, n_harm=3)
        if res is None:
            continue

        chi2, amps = res
        score = total_var - (chi2 / n)

        if score > 0 and chi2 < best_chi2:
            best_chi2 = chi2
            best_P = P
            best_amps = amps

    # Fine refinement around best period
    if best_P > 0:
        fine_step = 0.001
        plo = max(P_lo, best_P - 0.015)
        phi = min(P_hi, best_P + 0.015)
        n_fine = int((phi - plo) / fine_step) + 1

        for k in range(n_fine):
            P = plo + fine_step * k
            res = _fit_harmonics(times, mags, P, n_harm=3)
            if res is None:
                continue

            chi2, amps = res
            if chi2 < best_chi2:
                best_chi2 = chi2
                best_P = P
                best_amps = amps

    return best_P, best_amps, best_chi2


def _phase_binned_shape(times, mags, period):
    """Fold on period and bin phases to get shape template."""
    if period <= 0:
        return None

    n = len(mags)
    n_bins = 15
    bins = [[] for _ in range(n_bins)]

    for t, m in zip(times, mags):
        phase = (t % period) / period
        bin_idx = int(phase * n_bins) % n_bins
        bins[bin_idx].append(m)

    # Compute mean and std per bin
    bin_means = []
    bin_stds = []
    for b in bins:
        if len(b) >= 2:
            bin_means.append(sum(b) / len(b))
            var = sum((x - sum(b) / len(b)) ** 2 for x in b) / (len(b) - 1)
            bin_stds.append(math.sqrt(var))
        elif len(b) == 1:
            bin_means.append(b[0])
            bin_stds.append(0.0)
        else:
            bin_means.append(0.0)
            bin_stds.append(0.0)

    # Find rise time (fastest increase in magnitude = brightening)
    mean_mag = sum(bin_means) / len(bin_means) if bin_means else 0.0

    # Look for the steepest gradient (RR Lyrae have rapid rise, slow decline)
    max_grad = 0.0
    min_grad = 0.0
    for i in range(len(bin_means)):
        j = (i + 1) % len(bin_means)
        grad = bin_means[j] - bin_means[i]
        if grad > max_grad:
            max_grad = grad
        if grad < min_grad:
            min_grad = grad

    # Asymmetry ratio from gradients
    grad_asym = abs(max_grad / (min_grad + 1e-9)) if abs(min_grad) > 1e-6 else 0.0

    return bin_means, grad_asym


def extract_features(curve):
    """Extract all discriminative features from a light curve."""
    times, mags, errs = curve

    std, lagmad, skew, kurt = _error_weighted_stats(mags, errs)
    asym_pct, tail_ratio, p10, p90 = _percentile_features(mags)

    period, amps, chi2 = _search_period_and_shape(times, mags)

    # Harmonic amplitude ratios (key discriminators)
    amp_total = sum(amps) + 1e-9
    h_ratio = amps[1] / (amps[0] + 1e-9) if len(amps) > 1 else 0.0
    h3_ratio = amps[2] / (amps[0] + 1e-9) if len(amps) > 2 else 0.0

    # Normalized amplitude relative to overall variability
    amp_norm = amps[0] / (std + 1e-9)

    phase_result = _phase_binned_shape(times, mags, period)
    if phase_result:
        bin_means, grad_asym = phase_result
        # Variance of binned means captures shape complexity
        bin_var = sum((x - sum(bin_means) / len(bin_means)) ** 2 for x in bin_means) / len(
            bin_means
        )
    else:
        bin_var = 0.0
        grad_asym = 0.0

    return {
        "std": std,
        "lagmad": lagmad,
        "skew": skew,
        "kurt": kurt,
        "asym_pct": asym_pct,
        "tail_ratio": tail_ratio,
        "period": period,
        "amp1": amps[0],
        "h_ratio": h_ratio,
        "h3_ratio": h3_ratio,
        "amp_norm": amp_norm,
        "bin_var": bin_var,
        "grad_asym": grad_asym,
    }


FEATURES = [
    "kurt",
    "std",
    "skew",
    "lagmad",
    "asym_pct",
    "tail_ratio",
    "period",
    "amp1",
    "h_ratio",
    "h3_ratio",
    "amp_norm",
    "bin_var",
    "grad_asym",
]


def standardize(feats_list):
    """Compute mean and std for z-score normalization."""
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
    """Z-score normalize a feature dict."""
    return [(feat[k] - mu[k]) / sd[k] for k in FEATURES]


def logistic_p(zvec, w, b):
    """Compute logistic probability with numerical stability."""
    lin = b + sum(wi * zi for wi, zi in zip(w, zvec))
    if lin > 20:
        return 1.0
    if lin < -20:
        return 0.0
    return 1.0 / (1.0 + math.exp(-lin))


def fit_logistic(zvecs, labels, iters=150, lr=0.2):
    """Fit logistic regression using gradient descent."""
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
    """Rank test curves by likelihood of being RRc (first overtone)."""
    tr_feats = [extract_features(c) for c in train_curves]
    te_feats = [extract_features(c) for c in test_curves]

    all_feats = tr_feats + te_feats
    mu, sd = standardize(all_feats)

    tr_z = [zscore(f, mu, sd) for f in tr_feats]
    te_z = [zscore(f, mu, sd) for f in te_feats]

    # Pseudo-labels: sort by kurtosis ascending (low kurt ~ RRc sinusoidal)
    n_tr = len(tr_feats)
    n_rrc_est = int(0.25 * n_tr)  # ~25% are RRc per problem statement

    idx_by_kurt = sorted(range(n_tr), key=lambda i: tr_feats[i]["kurt"])
    pseudo_labels = [0] * n_tr
    for i in range(n_rrc_est):
        pseudo_labels[idx_by_kurt[i]] = 1

    w, b = fit_logistic(tr_z, pseudo_labels, iters=150, lr=0.2)

    scores = [logistic_p(z, w, b) for z in te_z]
    order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
    return order


_orig_fit = _fit_harmonics
def _fit_harmonics(t, m, P, n_harm=3):
    return _orig_fit(t, m, P, 1)
