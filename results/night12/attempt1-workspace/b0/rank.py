import math
import statistics


def _safe_div(a, b):
    return a / b if abs(b) > 1e-15 else 0.0


def _compute_features(times, mags, errs):
    n = len(mags)
    if n < 4:
        return [0.0] * 32

    mean_m = sum(mags) / n
    var_m = sum((m - mean_m) ** 2 for m in mags) / n
    std_m = math.sqrt(var_m) if var_m > 1e-15 else 1e-10

    sm = sorted(mags)
    med = sm[n // 2]
    q = [sm[int(f * (n - 1))] for f in [0.05, 0.1, 0.15, 0.25, 0.5, 0.75, 0.85, 0.9, 0.95]]
    p5, p10, p15, p25, _, p75, p85, p90, p95 = q
    rng = sm[-1] - sm[0]

    skew = sum(((m - mean_m) / std_m) ** 3 for m in mags) / n
    kurt = sum(((m - mean_m) / std_m) ** 4 for m in mags) / n - 3.0
    if n > 3:
        skew_adj = skew * math.sqrt(n * (n - 1)) / (n - 2)
    else:
        skew_adj = skew

    mad = sum(abs(m - med) for m in mags) / n
    iqr = p75 - p25
    bowley = _safe_div(p75 + p25 - 2 * med, iqr) if iqr > 1e-15 else 0.0

    tail_hi = sum(1 for m in mags if m > mean_m + std_m) / n
    tail_lo = sum(1 for m in mags if m < mean_m - std_m) / n

    nb = min(12, max(4, n // 4))
    bins = [0] * nb
    if rng > 1e-15:
        for m in mags:
            b = int((m - sm[0]) / rng * (nb - 0.001))
            bins[min(b, nb - 1)] += 1
        tot = sum(bins)
        if tot > 0:
            pr = [b / tot for b in bins if b > 0]
            ent = -sum(p * math.log(p + 1e-30) for p in pr)
            nent = _safe_div(ent, math.log(nb))
        else:
            nent = 0.5
    else:
        nent = 0.5

    span = times[-1] - times[0] if n > 1 else 0.0
    gaps = [times[i + 1] - times[i] for i in range(n - 1)] if n > 1 else []
    mgap = sum(gaps) / len(gaps) if gaps else 0.0

    mean_err = sum(errs) / n
    amp = rng
    s2r = _safe_div(std_m, rng) if rng > 1e-15 else 0.0
    m2r = _safe_div(mad, rng) if rng > 1e-15 else 0.0
    p5_95 = _safe_div(p95 - p5, std_m)
    p25_75 = _safe_div(iqr, std_m)
    p10_90 = _safe_div(p90 - p10, std_m)

    qskew = _safe_div((p90 - med) - (med - p10), p90 - p10) if (p90 - p10) > 1e-15 else 0.0
    outer = _safe_div((p95 - p75) + (p25 - p5), (p75 - p25)) if (p75 - p25) > 1e-15 else 0.0

    wq = sum(((m - med) / std_m) ** 3 for m in mags) / n
    wk = sum(((m - med) / std_m) ** 4 for m in mags) / n - 3.0

    return [skew_adj, kurt, wq, wk, bowley, qskew, nent, tail_hi, tail_lo,
            _safe_div(tail_hi, max(tail_lo, 1e-10)), std_m, mad, rng, amp,
            s2r, m2r, p5_95, p25_75, p10_90, outer,
            math.log(n + 1), mean_err, span, mgap,
            var_m, abs(skew), abs(kurt), abs(bowley),
            _safe_div(iqr, std_m), _safe_div(rng, std_m),
            skew, kurt]


def rank(train_curves, test_curves):
    all_curves = train_curves + test_curves
    nt = len(train_curves)
    ne = len(test_curves)
    na = nt + ne

    raw = [_compute_features(t, m, e) for t, m, e in all_curves]
    nf = len(raw[0])

    # Robust normalization (median / MAD per feature)
    medians = []
    scales = []
    for j in range(nf):
        col = sorted(r[j] for r in raw)
        med = col[na // 2]
        absdevs = sorted(abs(v - med) for v in col)
        mad = absdevs[na // 2] * 1.4826
        if mad < 1e-10:
            mad = (col[-1] - col[0]) / 4.0 + 1e-10
        medians.append(med)
        scales.append(mad)

    norm = [[(r[j] - medians[j]) / scales[j] for j in range(nf)] for r in raw]
    tn = norm[:nt]
    en = norm[nt:]

    # Select most discriminative features (exclude redundant raw skew/kurt, n-dependent)
    fi = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 16, 17, 18, 19]

    tf = [[s[j] for j in fi] for s in tn]
    ef = [[s[j] for j in fi] for s in en]
    nd = len(fi)

    # Multi-seed KMeans++ clustering on training data
    best_score = -1e30
    best_result = None

    import random as _rnd

    for seed in [42, 123, 7, 999]:
        rng = _rnd.Random(seed)

        # KMeans++ initialization
        c0_idx = rng.randrange(nt)
        c0 = tf[c0_idx][:]
        d2 = [sum((tf[i][j] - c0[j]) ** 2 for j in range(nd)) for i in range(nt)]

        c1_idx = max(range(nt), key=lambda i: d2[i])
        c1 = tf[c1_idx][:]

        # Add a third centroid candidate (might capture intermediate)
        d2max = [max(d2[i], sum((tf[i][j] - c1[j]) ** 2 for j in range(nd))) for i in range(nt)]
        total_d = sum(d2max)
        if total_d > 0:
            probs = [d / total_d for d in d2max]
            cumprobs = []
            cs = 0.0
            for p in probs:
                cs += p
                cumprobs.append(cs)
            c2_idx = 0
            u = rng.random()
            for idx, cp in enumerate(cumprobs):
                if u <= cp:
                    c2_idx = idx
                    break
        else:
            c2_idx = nt // 2

        centroids = [c0[:], c1[:], tf[c2_idx][:]]

        # KMeans iterations
        for _ in range(80):
            assigns = []
            for feats in tf:
                dists = [sum((feats[j] - centroids[k][j]) ** 2 for j in range(nd)) for k in range(3)]
                assigns.append(dists.index(min(dists)))

            new_centroids = []
            for k in range(3):
                members = [tf[i] for i in range(nt) if assigns[i] == k]
                if len(members) >= 2:
                    new_centroids.append([sum(f[j] for f in members) / len(members) for j in range(nd)])
                else:
                    new_centroids.append(centroids[k][:])

            if all(all(abs(new_centroids[k][j] - centroids[k][j]) < 1e-8 for j in range(nd)) for k in range(3)):
                break
            centroids = new_centroids

        # Identify which centroid is RRc (~25%) using astrophysical priors
        sizes = [sum(1 for a in assigns if a == k) for k in range(3)]

        # Feature indices in fi: norm_entropy=6, |bowley|=orig27->not in fi, tail_hi-tail_lo=9
        # fi = [0,1,2,3,4,5,6,7,8,9,11,12,16,17,18,19]
        # pos 6 = norm_entropy (higher for RRc)
        # pos 4 = bowley (closer to 0 for RRc)
        # pos 9 = tail_ratio (more balanced for RRc)

        rrc_scores = []
        for k in range(3):
            cent = centroids[k]
            sc = cent[6]  # entropy (higher = more uniform = RRc)
            sc -= abs(cent[4]) * 0.5  # |bowley| (lower = more symmetric = RRc)
            sc -= abs(cent[9]) * 0.3  # tail ratio deviation from 1
            rrc_scores.append(sc)

        # Primary RRc centroid: highest RRc score among smaller clusters
        order = sorted(range(3), key=lambda k: (sizes[k], -rrc_scores[k]))
        rrc_k = None
        for k in order:
            if sizes[k] <= nt * 0.45:
                rrc_k = k
                break
        if rrc_k is None:
            rrc_k = max(range(3), key=lambda k: rrc_scores[k])

        # Distance from RRc centroid for test points
        scores = []
        for feats in ef:
            dist = sum((feats[j] - centroids[rrc_k][j]) ** 2 for j in range(nd))
            scores.append(-dist)

        score_val = sum(scores) / len(scores) if scores else 0

        # Also compute silhouette-like quality
        sil = 0.0
        for i in range(nt):
            own_d = sum((tf[i][j] - centroids[assigns[i]][j]) ** 2 for j in range(nd))
            other_min = min(sum((tf[i][j] - centroids[k][j]) ** 2 for j in range(nd))
                          for k in range(3) if k != assigns[i])
            sil += (other_min - own_d) / max(other_min, own_d) + 1e-30
        sil /= nt

        total_score = score_val * 1000 + sil
        if total_score > best_score:
            best_score = total_score
            best_result = scores[:]

    scores = best_result

    # Refinement pass: blend in a secondary discriminant
    # Use additional features not in the main clustering for tie-breaking
    fi2 = [0, 1, 6, 4]  # skew_adj, kurtosis, entropy, bowley
    tf2 = [[s[j] for j in fi2] for s in tn]

    # Compute mean/std of these features for normalization
    n2 = len(fi2)
    f_means = [sum(s[j] for s in tf2) / nt for j in range(n2)]
    f_stds = []
    for j in range(n2):
        v = sum((s[j] - f_means[j]) ** 2 for s in tf2) / nt
        f_stds.append(math.sqrt(v) if v > 1e-15 else 1.0)

    # Build a simple RRc-ness score from these features
    # Weighted combination: positive weight = more RRc-like
    weights = [0.3, -0.2, 0.4, -0.3]  # higher skew_adj (less negative), lower kurt, higher entropy, lower |bowley|

    secondary = []
    for feats in ef:
        z = [(feats[j] - f_means[j]) / f_stds[j] for j in range(n2)]
        sc = sum(weights[j] * z[j] for j in range(n2))
        secondary.append(sc)

    # Blend primary and secondary scores (normalize both to [0,1] range)
    def normalize_to_unit(vals):
        lo = min(vals)
        hi = max(vals)
        if hi - lo < 1e-15:
            return [0.5] * len(vals)
        return [(v - lo) / (hi - lo) for v in vals]

    p_norm = normalize_to_unit(scores)
    s_norm = normalize_to_unit(secondary)

    blended = [0.7 * p_norm[i] + 0.3 * s_norm[i] for i in range(ne)]

    # Final ranking: most RRc-like first
    perm = sorted(range(ne), key=lambda i: -blended[i])
    return perm
