# rank.py - pulsation-mode discriminator for Gaia RR Lyrae light curves.
# Strategy: Improve upon the starting artifact (AP 0.9437) by incorporating
# noise-corrected statistics, better shape estimators (skewness/kurtosis),
# and refined period-folding metrics into a logistic regression trained on
# pseudo-labels derived from the strongest single feature (kurtosis).

import math
from statistics import median


def _basic_stats(mags, errs):
    n = len(mags)
    if n < 2:
        return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    mu = sum(mags) / n
    var = sum((m - mu) ** 2 for m in mags) / (n - 1)
    std = math.sqrt(var)

    diffs = sorted(abs(mags[i + 1] - mags[i]) for i in range(n - 1))
    lagmad = diffs[len(diffs) // 2] if diffs else 0.0

    med = median(mags)
    mad = median([abs(m - med) for m in mags]) if n > 0 else 0.0

    err2_mean = sum(e * e for e in errs) / n if n > 0 else 0.0

    if std > 1e-9:
        s3 = sum(((m - mu) / std) ** 3 for m in mags) / n
        s4 = sum(((m - mu) / std) ** 4 for m in mags) / n
        skew = s3
        kurt = s4 - 3.0
    else:
        skew = 0.0
        kurt = 0.0

    return std, lagmad, mad, skew, kurt, err2_mean


def _fold_stats(mags, times):
    n = len(mags)
    if n < 10:
        return 0.0, 0.0, 0.0, 0.0

    mu = sum(mags) / n
    var = sum((m - mu) ** 2 for m in mags) / (n - 1)
    total_var = var * (n - 1) / n if n > 1 else 0.0

    best_score = -1e9
    best_period = 0.35
    best_amp = 0.0
    best_harm21 = 0.0
    best_resid_std = 0.0

    P_lo, P_hi = 0.190, 0.735
    step_coarse = 0.0040

    for scale in range(2):
        if scale == 0:
            plo, phi, step = P_lo, P_hi, step_coarse
        else:
            c = best_period
            plo, phi, step = max(P_lo, c - 0.02), min(P_hi, c + 0.02), 0.0005

        nsteps = int((phi - plo) / step) + 1
        for k in range(nsteps):
            P = plo + step * k
            if P < P_lo or P > P_hi:
                continue

            omega = 2.0 * math.pi / P

            sc = ss = sy = scc = scs = sss = yc = ys = sw = 0.0
            for i in range(n):
                ph = omega * times[i]
                c_ = math.cos(ph)
                s_ = math.sin(ph)
                y = mags[i]
                sw += 1.0
                sy += y
                sc += c_
                ss += s_
                scc += c_ * c_
                scs += c_ * s_
                sss += s_ * s_
                yc += y * c_
                ys += y * s_

            a0 = sy / sw if sw > 1e-9 else 0.0
            b11 = scc - sc * sc / sw
            b12 = scs - sc * ss / sw
            b22 = sss - ss * ss / sw
            rhs1 = yc - sc * sy / sw
            rhs2 = ys - ss * sy / sw

            det = b11 * b22 - b12 * b12
            if abs(det) < 1e-12:
                a1c = a1s = 0.0
            else:
                a1c = (rhs1 * b22 - rhs2 * b12) / det
                a1s = (b11 * rhs2 - b12 * rhs1) / det

            omega2 = 2.0 * omega
            scc2 = scs2 = sss2 = yc2 = ys2 = 0.0
            for i in range(n):
                ph = omega2 * times[i]
                c_ = math.cos(ph)
                s_ = math.sin(ph)
                y = mags[i]
                scc2 += c_ * c_
                scs2 += c_ * s_
                sss2 += s_ * s_
                yc2 += y * c_
                ys2 += y * s_

            if abs(det) < 1e-12:
                a2c = a2s = 0.0
            else:
                a2c = (yc2 * b22 - ys2 * b12) / det
                a2s = (b11 * ys2 - b12 * yc2) / det

            a1sq = a1c * a1c + a1s * a1s
            a2sq = a2c * a2c + a2s * a2s
            amp = 2.0 * math.sqrt(a1sq + a2sq)

            chi1 = 0.0
            for i in range(n):
                ph = omega * times[i]
                mod = a0 + a1c * math.cos(ph) + a1s * math.sin(ph) \
                      + a2c * math.cos(omega2 * times[i]) + a2s * math.sin(omega2 * times[i])
                r = mags[i] - mod
                chi1 += r * r

            resid_std = math.sqrt(chi1 / n) if n > 0 else 0.0
            score_val = (total_var - chi1 / n) if total_var > 0 else 0.0
            if score_val > best_score:
                best_score = score_val
                best_period = P
                best_amp = amp
                best_harm21 = a2sq / a1sq if a1sq > 1e-8 else 0.0
                best_resid_std = resid_std

    return best_amp, best_harm21, best_resid_std, best_period


def extract_features(curve):
    times, mags, errs = curve
    std, lagmad, mad, skew, kurt, err2_mean = _basic_stats(mags, errs)
    amp, harm21, resid_std, period = _fold_stats(mags, times)
    
    # Derived features for noise handling and shape
    var_mag = std * std
    var_err = err2_mean
    
    # Corrected variance estimates (subtract noise)
    corr_var = max(0.0, var_mag - var_err)
    corr_std = math.sqrt(corr_var)
    
    # Ratio of corrected std to original std (noise fraction proxy)
    noise_frac = var_err / var_mag if var_mag > 1e-9 else 0.0
    
    return {
        "std": std,
        "lagmad": lagmad,
        "mad": mad,
        "skew": skew,
        "kurt": kurt,
        "amp": amp,
        "harm21": harm21,
        "resid_std": resid_std,
        "corr_std": corr_std,
        "noise_frac": noise_frac,
        "period": period,
    }


FEATURES = [
    "kurt", "std", "skew", "lagmad", "amp", "harm21",
    "resid_std", "corr_std", "noise_frac"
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

    # Pseudo-labels: sort by kurtosis ascending (low kurt = RRc-like per feedback)
    n_tr = len(tr_feats)
    n_rrc = int(0.26 * n_tr)
    idx_by_kurt = sorted(range(n_tr), key=lambda i: tr_feats[i]["kurt"])
    pseudo_labels = [0] * n_tr
    for i in range(n_rrc):
        pseudo_labels[idx_by_kurt[i]] = 1

    w, b = fit_logistic(tr_z, pseudo_labels, iters=80, lr=0.3)

    scores = [logistic_p(z, w, b) for z in te_z]
    order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
    return order
