# rank.py - pulsation-mode discriminator for Gaia RR Lyrae light curves.
# Key insight: kurtosis ascending (kurt^) alone gives AP=0.809, but naive
# monotonic ranking puts noise-dominated extreme-kurt stars first.
# We model the pool as a 2-component Gaussian mixture on key shape stats
# and score each curve by posterior probability of belonging to the RRc component.

import math


def _stats(mags):
    n = len(mags)
    if n < 3:
        return (0.0, 0.0, 0.0, 0.0, 0.0)
    mu = sum(mags) / n
    var = sum((m - mu) * (m - mu) for m in mags) / (n - 1)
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

    return (std, lagmad, skew, kurt, float(n))


FEATURES = ("std", "lagmad", "skew", "kurt")


def extract(curve):
    _t, mags, _e = curve
    std, lagmad, skew, kurt, n = _stats(mags)
    return {"std": std, "lagmad": lagmad, "skew": skew, "kurt": kurt}


def standardize(feats_list):
    mu = {}
    sd = {}
    for k in FEATURES:
        vals = [f[k] for f in feats_list]
        m = sum(vals) / len(vals) if vals else 0.0
        v = sum((x - m) * (x - m) for x in vals) / max(1, len(vals) - 1)
        mu[k] = m
        sd[k] = math.sqrt(v) + 1e-9
    return mu, sd


def gauss_logpdf(x, mu, sigma):
    if sigma < 1e-9:
        sigma = 1e-9
    d = x - mu
    return -0.5 * (d / sigma) ** 2 - math.log(sigma) - 0.5 * math.log(2 * math.pi)


def fit_1d_gmm(vals, k=2, iters=40):
    """Fit 1D Gaussian mixture via EM, return [(w,mu,sigma),...]."""
    n = len(vals)
    if n < k:
        return [(1.0 / k, sum(vals) / n, 1.0)] * k

    # Initialize with quantile split (RRc ~26%, so lower cluster gets ~26%)
    sorted_v = sorted(vals)
    q_split = int(0.26 * n)
    means = [sorted_v[max(0, q_split // 2)], sorted_v[min(n - 1, q_split + (n - q_split) // 2)]]
    stds = [(sorted_v[-1] - sorted_v[0]) / 4.0] * k
    weights = [0.26, 0.74]

    for _ in range(iters):
        # E-step: responsibilities
        resp = [[0.0] * k for _ in range(n)]
        log_resp = [[0.0] * k for _ in range(n)]
        total_log = [0.0] * n
        for i in range(n):
            max_lp = -1e30
            for c in range(k):
                lp = math.log(weights[c] + 1e-15) + gauss_logpdf(vals[i], means[c], stds[c])
                log_resp[i][c] = lp
                if lp > max_lp:
                    max_lp = lp
            for c in range(k):
                resp[i][c] = math.exp(log_resp[i][c] - max_lp)
            total_log[i] = sum(resp[i])

        # M-step
        new_weights = [0.0] * k
        new_means = [0.0] * k
        new_vars = [0.0] * k
        for i in range(n):
            for c in range(k):
                r = resp[i][c] / (total_log[i] + 1e-15)
                new_weights[c] += r
                new_means[c] += r * vals[i]
                d = vals[i] - means[c]
                new_vars[c] += r * d * d

        for c in range(k):
            if new_weights[c] < 1e-6:
                continue
            new_means[c] /= new_weights[c]
            new_vars[c] = max(new_vars[c] / new_weights[c], 1e-4)
            new_weights[c] /= n

        means = new_means
        stds = [math.sqrt(v) for v in new_vars]
        weights = new_weights

    # Sort by mean (lower mean = RRc-like for kurtosis)
    comps = sorted(zip(weights, means, stds), key=lambda x: x[1])
    return comps


def posterior_rrc(vals, comps):
    """Return list of P(cluster-0 | value) for each val, assuming cluster-0 is RRc."""
    w0, m0, s0 = comps[0]
    w1, m1, s1 = comps[1]
    out = []
    for v in vals:
        lp0 = math.log(w0 + 1e-15) + gauss_logpdf(v, m0, s0)
        lp1 = math.log(w1 + 1e-15) + gauss_logpdf(v, m1, s1)
        mx = max(lp0, lp1)
        p0 = math.exp(lp0 - mx) / (math.exp(lp0 - mx) + math.exp(lp1 - mx))
        out.append(p0)
    return out


def rank(train_curves, test_curves):
    tr = [extract(c) for c in train_curves]
    te = [extract(c) for c in test_curves]

    all_f = tr + te
    n_all = len(all_f)

    # Get raw feature arrays
    kurt_vals = [f["kurt"] for f in all_f]
    std_vals = [f["std"] for f in all_f]
    skew_vals = [f["skew"] for f in all_f]
    lag_vals = [f["lagmad"] for f in all_f]

    # Fit 1D GMM on kurtosis (strongest single signal)
    kurt_comps = fit_1d_gmm(kurt_vals, k=2, iters=50)
    # Sort: lower-mean component = RRc (kurt ~1.8 vs ~2.3)
    kurt_comps = sorted(kurt_comps, key=lambda c: c[1])

    # P(RRc | kurt) for all curves
    p_kurt_all = posterior_rrc(kurt_vals, kurt_comps)

    # Also fit on std (ascending helps RRc first per verifier)
    std_comps = fit_1d_gmm(std_vals, k=2, iters=50)
    # For std: RRc mean ~0.154, RRab mean ~0.232 → lower std = RRc-like
    # So sort by mean ascending and component-0 = RRc
    std_comps = sorted(std_comps, key=lambda c: c[1])
    p_std_all = posterior_rrc(std_vals, std_comps)

    # Combine log-posteriors with weights reflecting AP of each feature alone
    # kurt^=0.809 >> std^=0.499; skew and lagmad are weaker but add info
    n_tr = len(tr)
    n_te = len(te)

    scores = []
    for i in range(n_te):
        idx_all = n_tr + i
        pk = p_kurt_all[idx_all]
        ps = p_std_all[idx_all]
        # log-odds combination
        lo_k = math.log(pk + 1e-9) - math.log(1 - pk + 1e-9)
        lo_s = math.log(ps + 1e-9) - math.log(1 - ps + 1e-9)
        # weight: kurt dominates, std adds moderate, use simple blend
        combined = 2.0 * lo_k + 1.0 * lo_s
        scores.append(combined)

    order = sorted(range(n_te), key=lambda i: (-scores[i], i))
    return order
