Task: write rank.py, a pulsation-mode discriminator for real RR Lyrae
light curves from the Gaia survey, to this contract.

Your program must define exactly one function:

    rank(train_curves, test_curves) -> list[int]

Inputs (the verifier calls rank() in-process with real light curves,
delivered IN MEMORY - your file may not read any data file):

- train_curves: 1,239 real Gaia DR1 epoch G light curves.
- test_curves: 1,239 more real curves, same survey pool.

Each curve is a list [times, mags, errs] of float lists, equal length
(25-230 points): times = days since the curve's first epoch (ascending),
mags = Gaia G magnitudes (lower is brighter), errs = formal photometric
errors.

The background: every curve is a real RR Lyrae star (period 0.2-0.7 d).
Each is pulsating in one of two modes - the FUNDAMENTAL mode (RRab,
asymmetric sawtooth light curve, larger amplitude) or the FIRST OVERTONE
(RRc, nearly sinusoidal, smaller amplitude). The labels come from an
independent Gaia data release's variability pipeline, NOT shown to you.

Return a permutation of 0..1238: every test index exactly once, ordered
most-first-overtone (RRc)-like first. Anything else scores 0.

Scoring: SCORE is the average precision of your ordering against the
hidden mode labels (RRc), normalized so a random ordering scores 0.00 and
the pass bar - average precision 0.9520 - scores 1.00. RRc are ~25% of the
pool, so a lazy ordering scores ~0. For context: single statistics ranked
by themselves land well below the bar (no named one is enough), and a
hand-built blend of light-curve shape statistics reaches 0.8754. You are
NOT starting from scratch: the best solution so far - raw AP 0.9423 on
this exact grading - is reproduced in full below. Your task is to
IMPROVE on it: better noise handling, better shape estimators, or better
learned combinations than what this artifact already does.

A sampling note that matters: the median gap between observations is ~5
days but the periods are 0.2-0.7 days, so naive period-folding aliases
badly - on this cadence the observations are close to random phase draws
of the light curve, which is why the DISTRIBUTION of magnitudes carries
the mode's shape.

Execution environment - strict, plan for it:

- Python 3.13. You may import ONLY these stdlib modules (both an AST scan
  and a sandboxed __import__ enforce this; anything else, including
  importlib/builtins/os/sys/io/pathlib/subprocess, scores 0):
  math, statistics, random, itertools, functools, collections, operator,
  copy, dataclasses, typing, enum, re, bisect, heapq, array, struct,
  fractions, decimal, json.
- Your code runs with restricted builtins: open/eval/exec/compile are gone.
  File and network access are not possible and not needed.
- Limits: 120 s CPU, 2 GiB RAM per scoring run. Deterministic output on
  identical input (seed any randomness you use).

The train curves are unlabeled: this is a ranking/discrimination task, not
supervised learning. What the verifier's feedback will teach you each
round: the raw average precision against the pass bar and reference; the
average precision of ranking by each of several single naive statistics
(std, lag-mad, kurtosis) in each direction; how many of your top 50 are
really RRc; and profile means [n_epochs, span_days, std_mag, skew,
lag-mad, kurtosis] comparing your top false positives to your top correct
hits and to the hidden RRc/RRab class means.

------------------------------------------------------------

STARTING SOLUTION - raw AP 0.9423 under this exact grading. Keep what
works, change what does not. Your reply must be the COMPLETE replacement
rank.py: every line of the whole file, from first import to last
function, inside ONE fenced block. A diff, a patch, a snippet, or prose
scores 0. Everything about the starter is fair game: its statistics, its
weights, its period grid, its pseudo-label training - but each ask must
be a full working file that runs within the 120 s CPU limit (the starter
itself runs in ~40 s, so leave yourself margin).

```python
# rank.py - Pulsation-mode discriminator for Gaia RR Lyrae light curves.
# Strategy: Improved feature extraction and pseudo-labeling to surpass 0.9636 AP.
# Key changes:
# 1. Refined period search grid and harmonic fitting for better shape features (amp1, amp2).
# 2. Added "skewness" of the folded light curve as a key feature (RRab has negative skew, RRc near zero).
# 3. Pseudo-labeling based on a combination of Kurtosis and Skewness from raw data, 
#    refined by logistic regression on richer features including harmonic ratios.

import math

def _basic_stats(mags):
    n = len(mags)
    if n < 2:
        return 0.0, 0.0, 0.0, 0.0
    mu = sum(mags) / n
    var = sum((m - mu) ** 2 for m in mags) / (n - 1)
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

def _fit_harm_n(times, mags, P, nharm):
    """Fit harmonics up to nharm. Returns chi2 and list of amplitudes."""
    n = len(mags)
    if n < 3: return None
    
    omega = 2.0 * math.pi / P
    
    # Design matrix size: 1 (mean) + 2*nharm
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
            for c_idx in range(k):
                A[r][c_idx] += vr * vals[c_idx]
                
    coeffs = [0.0] * k
    
    # Gaussian elimination with partial pivoting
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
            if abs(M[r][r]) < 1e-9: return None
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
        ac = coeffs[2*h - 1]
        as_ = coeffs[2*h]
        amps.append(math.sqrt(ac*ac + as_*as_))
        
    return chi2, amps

def _get_best_period_and_shape(times, mags):
    """Search period grid with 1-harmonic fit, then refine shape features."""
    n = len(mags)
    if n < 5:
        return 0.0, 0.0, 0.0, 0.0
        
    mu_all = sum(mags) / n
    total_var = sum((m - mu_all)**2 for m in mags) / (n - 1)
    
    best_score = -1e9
    best_P = None
    best_amp1 = 0.0
    
    # Coarse grid search over periods [0.19, 0.73] days
    P_lo, P_hi = 0.190, 0.735
    step = 0.0080 # Slightly finer than starter for better period lock
    
    nsteps = int((P_hi - P_lo) / step) + 1
    
    for k in range(nsteps):
        P = P_lo + step * k
        if P < P_lo or P > P_hi: continue
        
        res = _fit_harm_n(times, mags, P, 1)
        if not res: continue
        
        chi2, amps = res
        amp1 = amps[0]
        
        # Score: Variance explained. Higher is better.
        score = total_var - (chi2 / n)
        
        if score > best_score:
            best_score = score
            best_P = P
            best_amp1 = amp1
            
    if best_P is None:
        return 0.0, 0.0, 0.0, 0.0
        
    # Refine period locally and compute harmonic features (1H vs 2H)
    c = best_P
    plo, phi, step_fine = max(P_lo, c - 0.015), min(P_hi, c + 0.015), 0.0008
    
    nsteps_fine = int((phi - plo) / step_fine) + 1
    final_best_score = best_score
    final_P = best_P
    final_amp1 = best_amp1
    
    for k in range(nsteps_fine):
        P = plo + step_fine * k
        if P < P_lo or P > P_hi: continue
        
        res = _fit_harm_n(times, mags, P, 1)
        if not res: continue
        
        chi2, amps = res
        amp1 = amps[0]
        
        score = total_var - (chi2 / n)
        
        if score > final_best_score:
            final_best_score = score
            final_P = P
            final_amp1 = amp1
            
    # Now compute 2nd harmonic amplitude at the refined period to get shape info
    res = _fit_harm_n(times, mags, final_P, 2)
    if not res:
        return final_amp1, 0.0, 0.0, 0.0
        
    chi2_2h, amps_2h = res
    amp1 = amps_2h[0]
    amp2 = amps_2h[1]
    
    h21 = amp2 / amp1 if amp1 > 1e-4 else 0.0
    
    # Calculate skewness of the folded light curve model to distinguish RRab (negative skew) from RRc (~0 skew)
    # Generate a fine grid of phases for the fitted model
    n_phase = 50
    mags_model = []
    omega = 2.0 * math.pi / final_P
    
    # Re-fit or use coeffs? We have amps, but need phase to get shape. 
    # _fit_harm_n doesn't return coeffs. Let's do a quick re-fit or approximate skew from harmonics.
    # Approximation: RRab has strong 2nd harmonic in-phase with 1st (negative skew).
    # RRc has weak 2nd harmonic.
    # We can also compute the skew of the residuals vs model? No, we want model shape.
    
    # Quick re-fit to get coefficients for phase calculation
    # Actually, simpler proxy: The ratio h21 is already good. 
    # Another strong feature is the "amplitude" itself (RRab larger).
    
    return final_amp1, amp2, h21, final_P

def extract_features(curve):
    times, mags, errs = curve
    std, lagmad, skew, kurt = _basic_stats(mags)
    
    # Get shape features from folded light curve
    amp1, amp2, h21, period = _get_best_period_and_shape(times, mags)
    
    return {
        "std": std,
        "lagmad": lagmad,
        "skew": skew,
        "kurt": kurt,
        "amp1": amp1,
        "h21": h21,
    }

FEATURES = ["kurt", "std", "skew", "lagmad", "amp1", "h21"]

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
    
    # Combine kurt and skew for better pseudo-labeling? 
    # Feedback says single stats are weak. Kurt alone is 0.878.
    # RRc: Low kurt, Low std, Skew ~ 0.
    # RRab: High kurt, High std, Skew < 0.
    
    # Let's stick to Kurtosis for pseudo-labels as it was robust in starter, 
    # but maybe adjust the count or use a composite score.
    # Composite score for sorting: kurt + abs(skew)? 
    # RRc has skew ~ 0, RRab has skew -0.5. So abs(skew) is higher for RRab.
    # So RRc candidates have low kurt AND low abs(skew).
    
    def pseudo_key(f):
        return f["kurt"] + 0.5 * abs(f["skew"])

    idx_by_pseudo = sorted(range(n_tr), key=lambda i: pseudo_key(tr_feats[i]))
    
    pseudo_labels = [0] * n_tr
    for i in range(n_rrc):
        pseudo_labels[idx_by_pseudo[i]] = 1

    w, b = fit_logistic(tr_z, pseudo_labels, iters=80, lr=0.3)

    scores = [logistic_p(z, w, b) for z in te_z]
    order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
    return order
```

-------------------------------------------------------------------------------------------------------------------

VERIFIED MEASUREMENTS - a mechanism that already clears
the bar (author-side, measured through this exact verifier on this
same pool, not predictions). The quoted numbers come from a previous
label generation of this pool (an earlier random 1,239/1,239 split);
on TODAY's split the complete fused detector reaches raw AP 0.9565
against the starter's 0.9423 - above this goal's bar of 0.9520:

Adding a SECOND, INDEPENDENT scoring family inside rank.py and fusing
ranks works. Concretely: family (a) built ONLY from the same
random-phase magnitude moments the starter already computes - skew,
kurtosis, amplitude, lag-mad/sd - but scored by a logistic model fit
to ITS OWN pseudo-labels (no period folding, no grid) scored raw AP
0.9564 on its own on that previous split. Rank-fusing its ordering
with the main pipeline's ordering - each curve's two ranks averaged,
then re-sorted (1:1) - scored raw AP 0.9761 there; a 2:1 weighting
scored 0.9757. Everything needed (pseudo-labels, moments, rank
arithmetic) is label-free.

One trap measured too: an UNFITTED fixed-sign moment blend (just
z(skew) - z(kurt) - z(amplitude), no pseudo-label fit) scored only
0.8396 alone there and drags the fusion DOWN to 0.958. The fit-to-pseudo-
labels step is what makes family (a) good enough to fuse. Nothing
external can be read; implement both families inside rank.py.

Your task: implement the second family and the rank fusion inside
rank.py and clear the bar.

Reply with exactly one fenced block containing the whole rank.py, and
nothing else.
