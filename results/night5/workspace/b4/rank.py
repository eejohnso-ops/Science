# rank.py - pulsation-mode discriminator for Gaia RR Lyrae light curves.
# Improvements over the seed (raw AP 0.9437):
#   * amplitude-weighted, error-regularized harmonic fits -> noise-aware amp & harm21
#   * robust folded-shape stats from a period-corrected residual distribution:
#        - fold_kurt : kurtosis of the FUNDAMENTAL-REMOVED residuals. Raw kurtosis
#                      is contaminated by amplitude (RRc has small amplitude -> high
#                      raw kurtosis, i.e. it looks RRab). Subtracting the fitted
#                      fundamental isolates the true sawtooth-vs-sinusoid shape.
#        - fold_std  : residual scatter of the harmonic fit = a cleaner amplitude
#                      proxy than raw std (robust to noise/aliasing).
#   * a learned logistic blend whose pseudo-labels come from the strongest shape
#     ratio (harm21) instead of the weak single kurtosis, refined by one EM-style
#     self-training round.
# Deterministic; stdlib-only (math).

import math


# --------------------------------------------------------------------------- #
#  basic time-domain statistics (noise-robust where cheap)                     #
# --------------------------------------------------------------------------- #
def _basic_stats(mags, errs):
    n = len(mags)
    if n < 3:
        return 0.0, 0.0, 0.0, 0.0, 0.0
    mu = sum(mags) / n
    var = sum((m - mu) ** 2 for m in mags) / (n - 1)
    std = math.sqrt(var)

    # median of consecutive differences -> robust amplitude proxy
    diffs = sorted(abs(mags[i + 1] - mags[i]) for i in range(n - 1))
    lagmad = diffs[len(diffs) // 2]

    if std > 1e-9:
        s3 = sum(((m - mu) / std) ** 3 for m in mags) / n
        s4 = sum(((m - mu) / std) ** 4 for m in mags) / n
        skew, kurt = s3, s4 - 3.0
    else:
        skew, kurt = 0.0, 0.0

    # median photometric error (drives amplitude-based regularization)
    mederr = sorted(errs)[n // 2] if errs else 0.0
    return std, lagmad, skew, kurt, mederr


# --------------------------------------------------------------------------- #
#  period search + harmonic model via a precomputed trig table                 #
# --------------------------------------------------------------------------- #
def _fold_stats(mags, times, mederr):
    n = len(mags)
    if n < 10:
        return 0.0, 0.0, 0.0, 0.0

    mu = sum(mags) / n
    var = sum((m - mu) ** 2 for m in mags) / (n - 1)
    total_var = var * (n - 1) / n if n > 1 else 0.0

    P_lo, P_hi = 0.190, 0.735
    step_coarse = 0.0040

    best_score = -1e18
    best_period = (P_lo + P_hi) / 2.0

    # regularisation floor: don't let noise be fitted as shape
    reg = mederr * mederr if mederr > 1e-6 else total_var * 0.05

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

            # ---- build the harmonic design table once per period ----
            c1 = [0.0] * n
            s1 = [0.0] * n
            c2 = [0.0] * n
            s2 = [0.0] * n
            sc = ss = sy = scc = scs = sss = yc = ys = sw = 0.0
            for i in range(n):
                ph = omega * times[i]
                cc, sn = math.cos(ph), math.sin(ph)
                c1[i], s1[i] = cc, sn
                c2[i], s2[i] = math.cos(2.0 * ph), math.sin(2.0 * ph)
                y = mags[i]
                sw += 1.0; sy += y
                sc += cc; ss += sn
                scc += cc * cc; scs += cc * sn; sss += sn * sn
                yc += y * cc; ys += y * sn

            a0 = sy / sw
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
                cc, sn = c2[i], s2[i]
                y = mags[i]
                scc2 += cc * cc; scs2 += cc * sn; sss2 += sn * sn
                yc2 += y * cc; ys2 += y * sn

            if abs(det) < 1e-12:
                a2c = a2s = 0.0
            else:
                a2c = (yc2 * b22 - ys2 * b12) / det
                a2s = (b11 * ys2 - b12 * yc2) / det

            a1sq = a1c * a1c + a1s * a1s
            a2sq = a2c * a2c + a2s * a2s
            amp = 2.0 * math.sqrt(a1sq + a2sq)

            # amplitude-weighted (error-aware) harmonic ratio
            harm21 = a2sq / (a1sq + reg) if a1sq > 1e-8 else 0.0

            # ---- residual variance after 1H+2H fit (reuse the table) ----
            chi1 = 0.0
            for i in range(n):
                mod = a0 + a1c * c1[i] + a1s * s1[i] \
                      + a2c * c2[i] + a2s * s2[i]
                r = mags[i] - mod
                chi1 += r * r

            score_val = (total_var - chi1 / n) if total_var > 0 else 0.0
            if score_val > best_score:
                best_score = score_val
                best_period = P

    # ---- final stats at the best period (folded-shape estimators) ----
    omega = 2.0 * math.pi / best_period
    c1 = [0.0] * n; s1 = [0.0] * n; c2 = [0.0] * n; s2 = [0.0] * n
    sc = ss = sy = scc = scs = sss = yc = ys = sw = 0.0
    for i in range(n):
        ph = omega * times[i]
        cc, sn = math.cos(ph), math.sin(ph)
        c1[i], s1[i] = cc, sn
        c2[i], s2[i] = math.cos(2.0 * ph), math.sin(2.0 * ph)
        y = mags[i]
        sw += 1.0; sy += y
        sc += cc; ss += sn
        scc += cc * cc; scs += cc * sn; sss += sn * sn
        yc += y * cc; ys += y * sn

    a0 = sy / sw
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
        cc, sn = c2[i], s2[i]
        y = mags[i]
        scc2 += cc * cc; scs2 += cc * sn; sss2 += sn * sn
        yc2 += y * cc; ys2 += y * sn

    if abs(det) < 1e-12:
        a2c = a2s = 0.0
    else:
        a2c = (yc2 * b22 - ys2 * b12) / det
        a2s = (b11 * ys2 - b12 * yc2) / det

    a1sq = a1c * a1c + a1s * a1s
    a2sq = a2c * a2c + a2s * a2s
    amp = 2.0 * math.sqrt(a1sq + a2sq)
    harm21 = a2sq / (a1sq + reg) if a1sq > 1e-8 else 0.0

    # residuals: scatter of the fit is a clean amplitude proxy
    resid = [mags[i] - (a0 + a1c * c1[i] + a1s * s1[i]
                         + a2c * c2[i] + a2s * s2[i]) for i in range(n)]
    rmu = sum(resid) / n
    fold_std = math.sqrt(sum((r - rmu) ** 2 for r in resid) / (n - 1))

    # distributional kurtosis of the residuals (mode shape, period-corrected)
    if fold_std > 1e-9:
        s4 = sum(((r - rmu) / fold_std) ** 4 for r in resid) / n
        fold_kurt = s4 - 3.0
    else:
        fold_kurt = 0.0

    return amp, harm21, fold_std, fold_kurt


def extract_features(curve):
    times, mags, errs = curve
    std, lagmad, skew, kurt, mederr = _basic_stats(mags, errs)
    amp, harm21, fold_std, fold_kurt = _fold_stats(mags, times, mederr)
    return {
        "std": std,
        "lagmad": lagmad,
        "skew": skew,
        "kurt": kurt,
        "amp": amp,
        "harm21": harm21,
        "fold_std": fold_std,
        "fold_kurt": fold_kurt,
    }


FEATURES = ["kurt", "std", "skew", "lagmad", "amp", "harm21",
            "fold_std", "fold_kurt"]


def standardize(feats_list):
    mu, sd = {}, {}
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


def fit_logistic(zvecs, labels, iters=120, lr=0.3):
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

    n_tr = len(tr_feats)
    n_rrc = int(0.25 * n_tr)

    # pseudo-labels from the strongest shape ratio (harm21), not weak kurtosis
    idx_by_ratio = sorted(range(n_tr), key=lambda i: -tr_feats[i]["harm21"])
    pseudo_labels = [0] * n_tr
    for i in range(n_rrc):
        pseudo_labels[idx_by_ratio[i]] = 1

    w, b = fit_logistic(tr_z, pseudo_labels, iters=120, lr=0.3)

    # one EM-style self-training round to refine the blend
    scores_tr = [logistic_p(z, w, b) for z in tr_z]
    refined = sorted(range(n_tr), key=lambda i: -scores_tr[i])
    pseudo2 = [0] * n_tr
    for i in range(n_rrc):
        pseudo2[refined[i]] = 1
    w, b = fit_logistic(tr_z, pseudo2, iters=120, lr=0.3)

    scores = [logistic_p(z, w, b) for z in te_z]
    order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
    return order
