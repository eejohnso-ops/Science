import math


def _fit_harmonics(x, y, max_harm=3):
    """Fit period and return harmonic amplitudes up to max_harm."""
    best = (-1.0, 0.0)
    # Finer grid for better period estimation
    n_steps = 500
    p_min = 0.29
    p_max = 0.57
    
    for k in range(n_steps):
        p = p_min + (p_max - p_min) * k / (n_steps - 1)
        c = sum(yi * math.cos(2 * math.pi * xi / p) for xi, yi in zip(x, y))
        s = sum(yi * math.sin(2 * math.pi * xi / p) for xi, yi in zip(x, y))
        pw = c * c + s * s
        if pw > best[0]:
            best = (pw, p)

    f = 1.0 / best[1]
    n = len(y)
    mu = sum(y) / n

    amps = []
    for k in range(1, max_harm + 1):
        c = sum((yi - mu) * math.cos(2 * math.pi * f * k * xi)
                for xi, yi in zip(x, y)) * 2 / n
        s = sum((yi - mu) * math.sin(2 * math.pi * f * k * xi)
                for xi, yi in zip(x, y)) * 2 / n
        amps.append(math.hypot(c, s))

    return amps


def rank(train_curves, test_curves):
    """Rank test curves by how class-1-like they are (most class-1 first)."""
    stats = []
    for x, y, e in test_curves:
        amps = _fit_harmonics(x, y, max_harm=3)
        
        a1 = amps[0]
        a2 = amps[1]
        a3 = amps[2]
        
        # Avoid division by zero
        if a1 < 1e-6:
            ratio = 0.0
        else:
            # Scale-invariant measure of non-sinusoidality
            ratio = (a2 * a2 + a3 * a3) / (a1 * a1)
            
        stats.append(ratio)

    return sorted(range(len(test_curves)), key=lambda i: -stats[i])
