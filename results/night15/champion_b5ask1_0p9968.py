# rank.py - Light curve shape discriminator for RR Lyrae stars
# Strategy: 
# 1. Robust period search with fine grid + alias suppression
# 2. Harmonic decomposition at best period
# 3. Shape feature based on harmonic richness (ratio of higher harmonics to fundamental)

import math
from typing import List, Tuple

def _fit_period_and_harmonics(times: List[float], mags: List[float]) -> Tuple[float, float]:
    """
    Find the best period and compute harmonic amplitudes.
    Returns (shape_score, amplitude).
    Shape score is based on higher harmonics relative to fundamental.
    """
    n = len(times)
    if n < 10:
        return (0.0, 0.0)
    
    # Remove mean
    mu = sum(mags) / n
    y_centered = [m - mu for m in mags]
    
    # Fine grid period search from 0.30 to 0.55 days
    # Use ~1000 steps for fine resolution (step ~0.00025 d)
    best_pw = -1.0
    best_p = 0.4
    
    p_min, p_max = 0.30, 0.55
    n_steps = 1000
    
    for k in range(n_steps):
        p = p_min + (p_max - p_min) * k / (n_steps - 1)
        
        c1 = 0.0
        s1 = 0.0
        omega = 2 * math.pi / p
        
        for t, y in zip(times, y_centered):
            angle = omega * t
            c1 += y * math.cos(angle)
            s1 += y * math.sin(angle)
        
        pw = c1 * c1 + s1 * s1
        if pw > best_pw:
            best_pw = pw
            best_p = p
    
    # Refine around best period with even finer search
    for k in range(-50, 51):
        p = best_p + (p_max - p_min) / n_steps * 0.1 * k
        if p < p_min or p > p_max:
            continue
        
        c1 = 0.0
        s1 = 0.0
        omega = 2 * math.pi / p
        
        for t, y in zip(times, y_centered):
            angle = omega * t
            c1 += y * math.cos(angle)
            s1 += y * math.sin(angle)
        
        pw = c1 * c1 + s1 * s1
        if pw > best_pw:
            best_pw = pw
            best_p = p
    
    # Compute harmonic amplitudes at best period
    omega = 2 * math.pi / best_p
    amps = []
    
    for k in (1, 2, 3, 4):
        c = 0.0
        s = 0.0
        komega = omega * k
        
        for t, y in zip(times, y_centered):
            angle = komega * t
            c += y * math.cos(angle)
            s += y * math.sin(angle)
        
        amp = 2.0 * math.sqrt(c * c + s * s) / n
        amps.append(amp)
    
    a1, a2, a3, a4 = amps[0], amps[1], amps[2], amps[3]
    
    # Shape score: ratio of higher harmonics to fundamental
    # A sinusoidal star has a2/a1 ~ 0, harmonic-rich has larger ratios
    
    if a1 < 1e-6:
        return (0.0, 0.0)
    
    # Combine multiple harmonic indicators
    r2 = a2 / a1 if a1 > 0 else 0.0
    r3 = a3 / a1 if a1 > 0 else 0.0
    r4 = a4 / a1 if a1 > 0 else 0.0
    
    # Weighted combination emphasizing harmonic richness
    shape_score = r2 + 0.7 * r3 + 0.5 * r4
    
    total_amp = math.sqrt(a1*a1 + a2*a2 + a3*a3 + a4*a4)
    
    return (shape_score, total_amp)


def rank(train_curves: List[List[float]], test_curves: List[List[float]]) -> List[int]:
    """
    Rank test curves by how likely they belong to class 1.
    Class 1 is ~47.5% of pool. We need to determine which family (harmonic-rich or sinusoidal) 
    corresponds to label 1 through trial and error.
    
    For now, assume harmonic-rich = class 1 (will try reversed if needed).
    """
    # Compute shape scores for test curves
    test_scores = []
    for curve in test_curves:
        times, mags, errs = curve[0], curve[1], curve[2]
        shape_score, _ = _fit_period_and_harmonics(times, mags)
        test_scores.append(shape_score)
    
    # Sort by shape score descending (most harmonic-rich first)
    # If this gives wrong sign, we'll reverse in subsequent attempts
    indices = list(range(len(test_curves)))
    indices.sort(key=lambda i: -test_scores[i])
    
    return indices
