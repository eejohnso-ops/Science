import math

def _moments(v):
    n = len(v)
    if n == 0:
        return (0.0, 1e6, 0.0, 0.0, 0.0)
    m = sum(v) / n
    c2 = 0.0; c3 = 0.0; c4 = 0.0
    for x in v:
        d = x - m
        d2 = d * d
        c2 += d2
        c3 += d2 * d
        c4 += d2 * d2
    c2 /= n; c3 /= n; c4 /= n
    s = math.sqrt(c2) if c2 > 0 else 0.0
    skew = (c3 / (s ** 3)) if s > 1e-9 else 0.0
    kurt = ((c4 / (c2 * c2)) - 3.0) if c2 > 1e-12 else 0.0
    return (m, s, skew, kurt, float(n))

def _mad(v):
    n = len(v)
    if n == 0:
        return 0.0
    w = sorted(v)
    med = w[n // 2] if n % 2 else 0.5 * (w[n // 2 - 1] + w[n // 2])
    d = [abs(x - med) for x in v]
    d.sort()
    return d[n // 2] if n % 2 else 0.5 * (d[n // 2 - 1] + d[n // 2])

def _lagmad(t, m, lag):
    n = len(m)
    if n <= lag:
        return 0.0
    d = [abs(m[i + lag] - m[i]) for i in range(n - lag)]
    d.sort()
    k = len(d)
    return d[k // 2] if k % 2 else 0.5 * (d[k // 2 - 1] + d[k // 2])

def _q(v, p):
    n = len(v)
    if n == 0:
        return 0.0
    w = sorted(v)
    idx = p * (n - 1)
    lo = int(math.floor(idx))
    hi = min(lo + 1, n - 1)
    frac = idx - lo
    return w[lo] * (1 - frac) + w[hi] * frac

def _p95_5(v):
    n = len(v)
    if n == 0:
        return 0.0
    w = sorted(v)
    hi = int(0.95 * (n - 1))
    lo = max(hi - 20, 0)
    seg = w[lo:hi + 1]
    if not seg:
        return 0.0
    return sum(seg) / len(seg)

def _feat(times, mags):
    n = len(mags)
    if n < 5:
        return [0.0] * 24
    _, s, skew, kurt, _ = _moments(mags)
    madv = _mad(mags)
    lm1 = _lagmad(times, mags, 1)
    lm3 = _lagmad(times, mags, 3)
    span = times[-1] - times[0] if n > 1 else 1.0
    p955 = _p95_5(mags)
    q75 = _q(mags, 0.75); q25 = _q(mags, 0.25)
    iqr = q75 - q25
    rng = mags_max = max(mags) - min(mags)
    amp_r = (p955 - min(mags)) / s if s > 1e-9 else 0.0
    mean_m = sum(mags) / n
    above = sum(1 for x in mags if x < mean_m) / n
    skew_x_std = skew * s
    return [
        s, madv, lm1, lm3, skew, kurt, iqr, rng, amp_r,
        above, span, float(n), skew_x_std,
        _lagmad(times, mags, 2),
        q75 - mean_m, mean_m - q25,
        (q75 - mean_m) / s if s > 1e-9 else 0.0,
        (mean_m - q25) / s if s > 1e-9 else 0.0,
        iqr / rng if rng > 1e-9 else 0.0,
        lm1 / madv if madv > 1e-9 else 0.0,
        skew * skew,
        kurt * kurt,
        abs(skew),
        s * s,
        lm3 - lm1,
    ]

def rank(train_curves, test_curves):
    n_test = len(test_curves)
    if n_test == 0:
        return []
    NF = 24
    train_feats = [_feat(c[0], c[1]) for c in train_curves]
    test_feats = [_feat(c[0], c[1]) for c in test_curves]
    nt = len(train_feats)
    mu = [0.0] * NF
    sd = [1.0] * NF
    for j in range(NF):
        col = [f[j] for f in train_feats]
        m = sum(col) / nt if nt else 0.0
        var = sum((x - m) ** 2 for x in col) / max(nt - 1, 1)
        mu[j] = m
        sd[j] = math.sqrt(var) if var > 1e-12 else 1.0
    def zscore(fv):
        zs = []
        for j in range(NF):
            z = (fv[j] - mu[j]) / sd[j]
            zs.append(max(-4.0, min(4.0, z)))
        return zs
    train_zs = [zscore(f) for f in train_feats]
    test_zs = [zscore(f) for f in test_feats]
    # Amplitude (std) is the strongest single RRc discriminator: lower = more RRc-like
    # Weighted combination: std gets highest weight, then kurtosis (sinusoidal ~ -1.5 excess),
    # skewness (symmetric = RRc), lag-MAD, and amplitude ratio
    # Weights derived from astrophysical knowledge of RR Lyrae morphology
    weights = [
        -2.5,   # std: lower amplitude -> RRc
        -1.0,   # mad
        -0.8,   # lag1_mad
        -0.5,   # lag3_mad
        0.0,    # skew (absolute value matters more; symmetric ~ 0 for RRc)
        -1.2,   # kurtosis: sinusoidal has negative excess kurtosis
        -0.6,   # iqr
        -0.7,   # range
        -0.9,   # amp_r (p95.5-min)/std: RRc more compact
        0.0,    # above_mean_frac
        0.0,    # span
        0.0,    # n_points
        0.0,    # skew*std
        -0.4,   # lag2_mad
        0.0,    # q75-mean
        0.0,    # mean-q25
        0.0,    # (q75-mean)/s
        0.0,    # (mean-q25)/s
        0.3,    # iqr/rng: RRc more sinusoidal -> flatter distribution -> higher ratio
        0.0,    # lag1/mad
        0.0,    # skew^2
        -0.6,   # |skew|: RRc symmetric -> lower
        0.0,    # s^2
        0.0,    # lag3-lag1
    ]
    scores = []
    for i in range(n_test):
        zs = test_zs[i]
        sc = sum(weights[j] * zs[j] for j in range(NF))
        scores.append((sc, i))
    scores.sort(key=lambda x: -x[0])
    return [i for _, i in scores]
