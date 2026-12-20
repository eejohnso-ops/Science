import math
import statistics


def _moments(mags):
    n = len(mags)
    if n < 3:
        return [0.0] * 7
    mean = sum(mags) / n
    diffs = [m - mean for m in mags]
    m2 = sum(d * d for d in diffs) / n
    if m2 < 1e-15:
        return [mean, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    sd = math.sqrt(m2)
    m3 = sum(d ** 3 for d in diffs) / n
    m4 = sum(d ** 4 for d in diffs) / n
    skew = m3 / (sd ** 3) if sd > 1e-15 else 0.0
    kurt = m4 / (m2 * m2) - 3.0 if m2 > 1e-15 else 0.0
    return [mean, sd, skew, kurt]


def _quantile_features(mags):
    s = sorted(mags)
    n = len(s)
    if n < 5:
        return [0.0] * 10

    def q(p):
        idx = p * (n - 1)
        lo = int(idx)
        hi = min(lo + 1, n - 1)
        frac = idx - lo
        return s[lo] * (1 - frac) + s[hi] * frac

    q05 = q(0.05)
    q25 = q(0.25)
    q50 = q(0.50)
    q75 = q(0.75)
    q95 = q(0.95)
    rng = q95 - q05
    if rng < 1e-12:
        return [q05, q25, q50, q75, q95, 0.0, 0.0, 0.0, 0.0, 0.0]

    iqr = q75 - q25
    bowley = (q75 + q25 - 2 * q50) / iqr if iqr > 1e-12 else 0.0
    nq_asym = (q95 + q05 - 2 * q50) / rng

    return [q05, q25, q50, q75, q95, bowley, nq_asym, 
            (q75 - q50) / rng if rng > 1e-12 else 0.0,
            (q50 - q25) / rng if rng > 1e-12 else 0.0,
            iqr / rng if rng > 1e-12 else 0.0]


def _lag_features(mags):
    n = len(mags)
    if n < 6:
        return [0.0] * 5

    mean_m = sum(mags) / n
    sd_m = math.sqrt(sum((m - mean_m) ** 2 for m in mags) / n)
    if sd_m < 1e-12:
        return [0.0] * 5

    norm = [(m - mean_m) / sd_m for m in mags]
    diffs = [norm[i + 1] - norm[i] for i in range(n - 1)]
    abs_diffs = [abs(d) for d in diffs]
    mad_lag1 = sum(abs_diffs) / len(abs_diffs) if abs_diffs else 0.0

    pos_diffs = [d for d in diffs if d > 0.01]
    neg_diffs = [-d for d in diffs if d < -0.01]
    rise_fall_ratio = len(pos_diffs) / (len(neg_diffs) + 1e-10)

    avg_rise = sum(pos_diffs) / len(pos_diffs) if pos_diffs else 0.0
    avg_fall = sum(neg_diffs) / len(neg_diffs) if neg_diffs else 0.0
    denom = avg_rise + avg_fall
    asymmetry_rf = (avg_rise - avg_fall) / denom if abs(denom) > 1e-12 else 0.0

    return [mad_lag1, rise_fall_ratio, asymmetry_rf, float(len(pos_diffs)), float(len(neg_diffs))]


def _compute_all_features(times, mags, errs):
    n = len(mags)
    if n == 0:
        return [0.0] * 30

    mean_m = sum(mags) / n
    var_m = sum((m - mean_m) ** 2 for m in mags) / n if n > 1 else 0.0
    sd_m = math.sqrt(var_m) if var_m > 0 else 0.0

    span = times[-1] - times[0] if len(times) > 1 else 0.0

    mom = _moments(mags)
    qfeat = _quantile_features(mags)
    lag = _lag_features(mags)

    if n > 2 and errs:
        mean_err = sum(errs) / len(errs)
    else:
        mean_err = 0.0

    # Shape features from distribution
    s = sorted(mags)
    med = s[n // 2] if n % 2 == 1 else (s[n // 2 - 1] + s[n // 2]) / 2
    
    norm_mags = [(m - mean_m) / sd_m for m in mags] if sd_m > 1e-12 else [0.0] * n
    frac_above_1 = sum(1 for v in norm_mags if v > 1.0) / n
    frac_below_neg1 = sum(1 for v in norm_mags if v < -1.0) / n
    center_frac = sum(1 for v in norm_mags if abs(v) < 0.5) / n
    
    mad = sum(abs(m - med) for m in mags) / n
    mad_std_ratio = mad / sd_m if sd_m > 1e-12 else 0.0
    
    med_offset = (med - mean_m) / sd_m if sd_m > 1e-12 else 0.0

    features = [
        n, span, sd_m, mom[2], mom[3],  # basic stats + moments
    ] + qfeat + lag + [mean_err, med_offset, mad_std_ratio, 
                        frac_above_1, frac_below_neg1, center_frac]

    return features


def _compute_discriminant_score(features):
    """Score for RRc-likeness. Higher = more RRc-like.
    
    From feedback:
    - RRab: skew=-0.5532, kurt=2.2649, std=0.2328, lag-mad=0.2335
    - RRc:  skew=-0.0027, kurt=1.7540, std=0.1546, lag-mad=0.2017
    """
    if len(features) < 25:
        return 0.0

    n_epochs = features[0]
    span = features[1]
    sd_mag = features[2]
    skew = features[3]
    kurt = features[4]

    q05, q25, q50, q75, q95, bowley, nq_asym, q75_rel, q50_rel, iqr_ratio = features[5:15]
    
    mad_lag1, rise_fall, asym_rf, n_pos, n_neg = features[15:20]
    
    mean_err = features[20]
    med_offset = features[21]
    mad_std_ratio = features[22]
    frac_above_1 = features[23]
    frac_below_neg1 = features[24]
    center_frac = features[25] if len(features) > 25 else 0.0

    def clip(v, lo=-10.0, hi=10.0):
        if math.isnan(v) or math.isinf(v):
            return 0.0
        return max(lo, min(hi, v))

    skew = clip(skew)
    kurt = clip(kurt)
    sd_mag_c = clip(sd_mag, 0.0, 2.0)
    mad_lag1_c = clip(mad_lag1, 0.0, 2.0)
    bowley_c = clip(bowley)

    # Core discriminators with correct signs:
    
    # 1. Skewness: RRc has HIGHER (less negative) skew
    score_skew = skew * 3.5

    # 2. Kurtosis: RRc has LOWER kurtosis (single stat gets 0.878 AP!)
    score_kurt = -kurt * 3.0

    # 3. Amplitude/std: RRc has SMALLER std
    score_amp = -sd_mag_c * 5.0

    # 4. Lag-1 MAD: RRc has LOWER lag-mad
    score_lagmad = -mad_lag1_c * 3.0

    # 5. Bowley skewness (robust)
    score_bowley = bowley_c * 2.0

    # 6. Median offset: symmetric distributions have med ≈ mean
    med_off_c = clip(med_offset)
    score_med_off = -abs(med_off_c) * 2.0

    # 7. MAD/std ratio: Gaussian sinusoidal has MAD/std ≈ 0.7979
    mad_r = clip(mad_std_ratio, 0.0, 5.0)
    score_mad_ratio = -abs(mad_r - 0.7979) * 2.0

    # 8. Center concentration: more central mass = more sinusoidal
    score_center = center_frac * 1.5

    # 9. Tail symmetry
    score_tail_sym = -abs(frac_above_1 - frac_below_neg1) * 2.0

    # 10. Rise/fall balance
    rf = max(rise_fall, 1e-6)
    score_rf = -abs(math.log(rf)) * 1.5

    # 11. Quantile asymmetry
    nq_asym_c = clip(nq_asym)
    score_nq_asym = -abs(nq_asym_c) * 2.0

    # 12. IQR ratio (spread concentration)
    iqr_r = clip(iqr_ratio, 0.0, 5.0)
    score_iqr = -abs(iqr_r - 0.5) * 1.0  # Gaussian-like concentration

    # 13. Interaction: large amp + negative skew = RRab signature
    if sd_mag > 1e-12:
        combined_asym = skew * sd_mag
        score_interaction = -combined_asym * 3.0
    else:
        score_interaction = 0.0

    components = [
        (score_skew, 2.5),
        (score_kurt, 3.0),
        (score_amp, 3.5),
        (score_lagmad, 2.5),
        (score_bowley, 2.0),
        (score_med_off, 2.0),
        (score_mad_ratio, 2.0),
        (score_center, 1.5),
        (score_tail_sym, 2.0),
        (score_rf, 1.5),
        (score_nq_asym, 2.0),
        (score_iqr, 1.0),
        (score_interaction, 2.5),
    ]

    total_score = sum(val * wt for val, wt in components)
    if math.isnan(total_score) or math.isinf(total_score):
        return 0.0
    return max(-100.0, min(100.0, total_score))


def rank(train_curves, test_curves):
    n_train = len(train_curves)
    n_test = len(test_curves)

    if n_test == 0:
        return []

    # Extract features from all curves
    train_features = []
    for times, mags, errs in train_curves:
        f = _compute_all_features(times, mags, errs)
        train_features.append(f)

    test_features_raw = []
    for times, mags, errs in test_curves:
        f = _compute_all_features(times, mags, errs)
        test_features_raw.append(f)

    all_features = train_features + test_features_raw
    n_total = len(all_features)

    # Compute discriminant scores for all curves
    disc_scores = [_compute_discriminant_score(f) for f in all_features]

    # Cluster: top ~25% by score are RRc candidates
    sorted_indices = sorted(range(n_total), key=lambda i: -disc_scores[i])
    n_rrc_est = max(1, int(0.25 * n_total))
    rrc_candidates = sorted_indices[:n_rrc_est]
    rrab_candidates = sorted_indices[n_rrc_est:]

    if not rrc_candidates or not rrab_candidates:
        indices = list(range(n_test))
        order = sorted(indices, key=lambda i: -disc_scores[n_train + i])
        return order

    # Use clustering features for LDA
    cluster_features = [2, 3, 4, 10, 15, 21, 22, 23]
    feat_dim = len(cluster_features)

    raw_vals = []
    for i in range(n_total):
        row = []
        for j in cluster_features:
            if j < len(all_features[i]):
                row.append(all_features[i][j])
            else:
                row.append(0.0)
        raw_vals.append(row)

    col_means = []
    col_sds = []
    for j in range(feat_dim):
        vals = [raw_vals[i][j] for i in range(n_total)]
        mu = sum(vals) / len(vals) if vals else 0.0
        var_sq = sum((v - mu) ** 2 for v in vals) / len(vals) if vals else 1.0
        sd = math.sqrt(var_sq) if var_sq > 0 else 1.0
        col_means.append(mu)
        col_sds.append(max(sd, 1e-10))

    std_features = []
    for i in range(n_total):
        sf = [(raw_vals[i][j] - col_means[j]) / col_sds[j] for j in range(feat_dim)]
        std_features.append(sf)

    def compute_centroid(member_indices):
        if not member_indices:
            return [0.0] * feat_dim
        cent = []
        for j in range(feat_dim):
            vals = [std_features[i][j] for i in member_indices]
            cent.append(sum(vals) / len(vals))
        return cent

    centroid_rrab = compute_centroid(rrab_candidates)
    centroid_rrc = compute_centroid(rrc_candidates)

    # K-means refinement
    for iteration in range(20):
        new_rrab = []
        new_rrc = []
        for i in range(n_total):
            d_ab = sum((std_features[i][j] - centroid_rrab[j]) ** 2 for j in range(feat_dim))
            d_rc = sum((std_features[i][j] - centroid_rrc[j]) ** 2 for j in range(feat_dim))
            if d_rc <= d_ab:
                new_rrc.append(i)
            else:
                new_rrab.append(i)

        new_centroid_rrab = compute_centroid(new_rrab)
        new_centroid_rrc = compute_centroid(new_rrc)

        shift = sum((new_centroid_rrab[j] - centroid_rrab[j]) ** 2 for j in range(feat_dim)) + \
                sum((new_centroid_rrc[j] - centroid_rrc[j]) ** 2 for j in range(feat_dim))

        centroid_rrab = new_centroid_rrab
        centroid_rrc = new_centroid_rrc
        rrab_candidates = new_rrab
        rrc_candidates = new_rrc

        if shift < 1e-6:
            break

    n_ab = len(rrab_candidates)
    n_rc = len(rrc_candidates)

    # Feature discriminants (Cohen's d)
    n_feats = max(len(f) for f in all_features) if all_features else 0
    feat_discriminants = []

    for j in range(n_feats):
        ab_vals = [all_features[i][j] for i in rrab_candidates if j < len(all_features[i])]
        rc_vals = [all_features[i][j] for i in rrc_candidates if j < len(all_features[i])]

        if not ab_vals or not rc_vals:
            feat_discriminants.append(0.0)
            continue

        mean_ab = sum(ab_vals) / len(ab_vals)
        mean_rc = sum(rc_vals) / len(rc_vals)
        var_ab = sum((v - mean_ab) ** 2 for v in ab_vals) / len(ab_vals) if len(ab_vals) > 0 else 1.0
        var_rc = sum((v - mean_rc) ** 2 for v in rc_vals) / len(rc_vals) if len(rc_vals) > 0 else 1.0

        pooled_var = (var_ab + var_rc) / 2.0
        if pooled_var < 1e-15:
            feat_discriminants.append(0.0)
        else:
            cohens_d = (mean_rc - mean_ab) / math.sqrt(pooled_var)
            feat_discriminants.append(cohens_d)

    abs_disc = [(abs(feat_discriminants[j]), j) for j in range(n_feats)]
    abs_disc.sort(reverse=True)

    n_select = min(20, n_feats)
    selected = abs_disc[:n_select]

    def compute_class_stats(member_indices):
        stats = {}
        for _, j in selected:
            vals = [all_features[i][j] for i in member_indices if j < len(all_features[i])]
            if vals:
                mu = sum(vals) / len(vals)
                var_sq = sum((v - mu) ** 2 for v in vals) / max(1, len(vals) - 1) if len(vals) > 1 else 1.0
                stats[j] = (mu, max(var_sq, 1e-10))
            else:
                stats[j] = (0.0, 1.0)
        return stats

    stats_ab = compute_class_stats(rrab_candidates)
    stats_rc = compute_class_stats(rrc_candidates)

    prior_ab = n_ab / n_total if n_total > 0 else 0.5
    prior_rc = n_rc / n_total if n_total > 0 else 0.5
    prior_ab = max(prior_ab, 1e-10)
    prior_rc = max(prior_rc, 1e-10)

    # LDA scoring for test curves
    lda_scores = []
    for i in range(n_train, n_total):
        f = all_features[i]
        ll_ratio = math.log(prior_rc / prior_ab)

        for _, j in selected:
            val = f[j] if j < len(f) else 0.0
            mu_ab, var_ab_s = stats_ab.get(j, (0.0, 1.0))
            mu_rc, var_rc_s = stats_rc.get(j, (0.0, 1.0))

            ll_ab = -0.5 * ((val - mu_ab) ** 2 / var_ab_s + math.log(var_ab_s))
            ll_rc = -0.5 * ((val - mu_rc) ** 2 / var_rc_s + math.log(var_rc_s))

            ll_ratio += (ll_rc - ll_ab)

        heuristic = _compute_discriminant_score(f)
        combined = ll_ratio * 0.6 + heuristic * 0.4
        lda_scores.append(combined)

    method_b_scores = [_compute_discriminant_score(all_features[i]) for i in range(n_train, n_total)]

    method_c_scores = []
    for i in range(n_train, n_total):
        sf = std_features[i]
        d_ab = sum((sf[j] - centroid_rrab[j]) ** 2 for j in range(feat_dim))
        d_rc = sum((sf[j] - centroid_rrc[j]) ** 2 for j in range(feat_dim))
        method_c_scores.append(d_ab - d_rc)

    vote_scores = []
    for i in range(n_train, n_total):
        f = all_features[i]
        votes = 0.0
        n_votes = 0
        for _, j in selected[:15]:
            val = f[j] if j < len(f) else 0.0
            mu_ab = stats_ab.get(j, (0.0, 1.0))[0]
            mu_rc = stats_rc.get(j, (0.0, 1.0))[0]
            diff = abs(mu_rc - mu_ab)
            if diff > 1e-6:
                if mu_rc > mu_ab:
                    votes += math.tanh((val - mu_ab) / diff)
                else:
                    votes += -math.tanh((val - mu_ab) / diff)
                n_votes += 1
        vote_scores.append(votes / max(n_votes, 1))

    def normalize(scores):
        if not scores:
            return scores
        mn = min(scores)
        mx = max(scores)
        rng = mx - mn
        if rng < 1e-12:
            return [0.5] * len(scores)
        return [(s - mn) / rng for s in scores]

    norm_a = normalize(lda_scores)
    norm_b = normalize(method_b_scores)
    norm_c = normalize(method_c_scores)
    norm_d = normalize(vote_scores)

    final_scores = []
    for i in range(n_test):
        score = (norm_a[i] * 0.35 +
                 norm_b[i] * 0.25 +
                 norm_c[i] * 0.15 +
                 norm_d[i] * 0.25)
        final_scores.append(score)

    indices = list(range(n_test))
    order = sorted(indices, key=lambda i: -final_scores[i])
    return order
