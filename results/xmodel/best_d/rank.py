import math


def _basic_stats(mags):
    n = len(mags)
    if n < 2:
        return 0.0, 0.0, 0.0, 0.0, 0.0
    mu = sum(mags) / n
    var = sum((m - mu) ** 2 for m in mags) / (n - 1)
    std = math.sqrt(var)

    diffs = sorted(abs(mags[i + 1] - mags[i]) for i in range(n - 1))
    lagmad = diffs[len(diffs) // 2] if diffs else 0.0

    # Range-based amplitude estimate (robust to outliers)
    sorted_m = sorted(mags)
    p10_idx = max(0, int(0.1 * n))
    p90_idx = min(n - 1, int(0.9 * n))
    amp_range = sorted_m[p90_idx] - sorted_m[p10_idx]

    if std > 1e-9:
        s3 = sum(((m - mu) / std) ** 3 for m in mags) / n
        s4 = sum(((m - mu) / std) ** 4 for m in mags) / n
        skew = s3
        kurt = s4 - 3.0
    else:
        skew = 0.0
        kurt = 0.0

    return std, lagmad, skew, kurt, amp_range


def _fit_harm_n(times, mags, P, nharm):
    n = len(mags)
    if n < 3:
        return None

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
            row_r = A[r]
            for c_idx in range(k):
                row_r[c_idx] += vr * vals[c_idx]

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
        ac = coeffs[2 * h - 1]
        as_ = coeffs[2 * h]
        amps.append(math.sqrt(ac * ac + as_ * as_))

    return chi2, amps


def _period_search_shape(times, mags):
    n = len(mags)
    if n < 5:
        return 0.0, 0.0, 0.0, 0.0

    mu_all = sum(mags) / n
    total_var = sum((m - mu_all) ** 2 for m in mags) / (n - 1)

    best_score = -1e9
    best_P = None
    best_amp1 = 0.0

    P_lo, P_hi = 0.190, 0.735
    step = 0.0080
    nsteps = int((P_hi - P_lo) / step) + 1

    for k in range(nsteps):
        P = P_lo + step * k
        res = _fit_harm_n(times, mags, P, 1)
        if not res:
            continue
        chi2, amps = res
        amp1 = amps[0]
        score = total_var - (chi2 / n)
        if score > best_score:
            best_score = score
            best_P = P
            best_amp1 = amp1

    if best_P is None:
        return 0.0, 0.0, 0.0, 0.0

    c = best_P
    plo, phi = max(P_lo, c - 0.015), min(P_hi, c + 0.015)
    step_fine = 0.0008
    nsteps_fine = int((phi - plo) / step_fine) + 1
    final_best_score = best_score
    final_P = best_P
    final_amp1 = best_amp1

    for k in range(nsteps_fine):
        P = plo + step_fine * k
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

    res = _fit_harm_n(times, mags, final_P, 2)
    if not res:
        return final_amp1, 0.0, 0.0, final_P

    chi2_2h, amps_2h = res
    amp1 = amps_2h[0]
    amp2 = amps_2h[1]
    h21 = amp2 / amp1 if amp1 > 1e-4 else 0.0

    return final_amp1, amp2, h21, final_P


def extract_features_A(curve):
    """Family A: moment-based features only (no period folding)."""
    times, mags, errs = curve
    std, lagmad, skew, kurt, amp_range = _basic_stats(mags)

    # Signal-to-noise ratio estimate
    n = len(mags)
    if n >= 2:
        mean_err_sq = sum(e * e for e in errs) / n
        signal_var = max(0.0, std * std - mean_err_sq)
        snr = math.sqrt(signal_var) / (std + 1e-9)
    else:
        snr = 0.0

    # Ratio of lagmad to std (shape indicator)
    ratio_lagmad_std = lagmad / std if std > 1e-9 else 0.0

    return {
        "std": std,
        "lagmad": lagmad,
        "skew": skew,
        "kurt": kurt,
        "amp_range": amp_range,
        "snr": snr,
        "ratio_lagmad_std": ratio_lagmad_std,
    }


def extract_features_B(curve):
    """Family B: period-folding + harmonic features."""
    times, mags, errs = curve
    std, lagmad, skew, kurt, amp_range = _basic_stats(mags)

    amp1, amp2, h21, period = _period_search_shape(times, mags)

    # Variance explained by the period fit
    n = len(mags)
    if n >= 5 and period > 0:
        mu_all = sum(mags) / n
        total_var = sum((m - mu_all) ** 2 for m in mags) / (n - 1)
        expl_frac = min(1.0, (amp1 * amp1) / max(total_var, 1e-9))
    else:
        expl_frac = 0.0

    return {
        "std": std,
        "lagmad": lagmad,
        "skew": skew,
        "kurt": kurt,
        "amp1": amp1,
        "h21": h21,
        "expl_frac": expl_frac,
    }


def standardize(feats_list, feat_names):
    mu = {}
    sd = {}
    for k in feat_names:
        vals = [f.get(k, 0.0) for f in feats_list]
        m = sum(vals) / len(vals) if vals else 0.0
        v = sum((x - m) ** 2 for x in vals) / max(1, len(vals) - 1)
        mu[k] = m
        sd[k] = math.sqrt(v) + 1e-9
    return mu, sd


def zscore(feat, mu, sd, feat_names):
    return [(feat.get(k, 0.0) - mu[k]) / sd[k] for k in feat_names]


def logistic_p(zvec, w, b):
    lin = b + sum(wi * zi for wi, zi in zip(w, zvec))
    if lin > 20:
        return 1.0
    if lin < -20:
        return 0.0
    return 1.0 / (1.0 + math.exp(-lin))


def fit_logistic(zvecs, labels, feat_names, iters=120, lr=0.3):
    nf = len(feat_names)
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
    # ---- Family A: Moment-based features (no period folding) ----
    FA_NAMES = ["std", "lagmad", "skew", "kurt", "amp_range", "snr", "ratio_lagmad_std"]

    tr_A = [extract_features_A(c) for c in train_curves]
    te_A = [extract_features_A(c) for c in test_curves]

    all_A = tr_A + te_A
    mu_A, sd_A = standardize(all_A, FA_NAMES)

    tr_zA = [zscore(f, mu_A, sd_A, FA_NAMES) for f in tr_A]
    te_zA = [zscore(f, mu_A, sd_A, FA_NAMES) for f in te_A]

    # Pseudo-labels for Family A: low kurt + |skew| indicates RRc (sinusoidal)
    n_tr = len(tr_A)
    n_rrc = int(0.26 * n_tr)

    def pseudo_key_A(f):
        return f["kurt"] + 0.5 * abs(f["skew"])

    idx_by_pseudo_A = sorted(range(n_tr), key=lambda i: pseudo_key_A(tr_A[i]))
    pseudo_labels_A = [0] * n_tr
    for i in range(n_rrc):
        pseudo_labels_A[idx_by_pseudo_A[i]] = 1

    wA, bA = fit_logistic(tr_zA, pseudo_labels_A, FA_NAMES, iters=120, lr=0.3)
    scores_A = [logistic_p(z, wA, bA) for z in te_zA]

    # Rank from Family A (higher score = more RRc-like)
    order_A = sorted(range(len(scores_A)), key=lambda i: (-scores_A[i], i))
    rank_A = [0] * len(order_A)
    for r, idx in enumerate(order_A):
        rank_A[idx] = r

    # ---- Family B: Period-folding + harmonic features ----
    FB_NAMES = ["std", "lagmad", "skew", "kurt", "amp1", "h21", "expl_frac"]

    tr_B = [extract_features_B(c) for c in train_curves]
    te_B = [extract_features_B(c) for c in test_curves]

    all_B = tr_B + te_B
    mu_B, sd_B = standardize(all_B, FB_NAMES)

    tr_zB = [zscore(f, mu_B, sd_B, FB_NAMES) for f in tr_B]
    te_zB = [zscore(f, mu_B, sd_B, FB_NAMES) for f in te_B]

    # Pseudo-labels for Family B: similar strategy but with harmonic features
    def pseudo_key_B(f):
        return f["kurt"] + 0.5 * abs(f["skew"]) + 0.2 * f.get("h21", 0.0)

    idx_by_pseudo_B = sorted(range(n_tr), key=lambda i: pseudo_key_B(tr_B[i]))
    pseudo_labels_B = [0] * n_tr
    for i in range(n_rrc):
        pseudo_labels_B[idx_by_pseudo_B[i]] = 1

    wB, bB = fit_logistic(tr_zB, pseudo_labels_B, FB_NAMES, iters=120, lr=0.3)
    scores_B = [logistic_p(z, wB, bB) for z in te_zB]

    order_B = sorted(range(len(scores_B)), key=lambda i: (-scores_B[i], i))
    rank_B = [0] * len(order_B)
    for r, idx in enumerate(order_B):
        rank_B[idx] = r

    # ---- Rank fusion: average of both families' ranks ----
    n_test = len(test_curves)
    fused_scores = [(rank_A[i] + rank_B[i], i) for i in range(n_test)]
    fused_scores.sort(key=lambda x: (x[0], x[1]))
    order = [idx for _, idx in fused_scores]

    return order
