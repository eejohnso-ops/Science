import math
import random

def _engineer_features(raw):
    """Build derived astrophysical features from 32 raw PS1 features."""
    f = list(raw)
    
    bands = {}
    band_names = ['g', 'r', 'i', 'z', 'y']
    for b in range(5):
        base = b * 6
        bands[band_names[b]] = {
            'mag': f[base],
            'err': f[base + 1],
            'std': f[base + 2],
            'min': f[base + 3],
            'max': f[base + 4],
            'npt': f[base + 5],
        }
    
    derived = []
    
    # Cross-band colors
    colors = [
        bands['g']['mag'] - bands['r']['mag'],
        bands['r']['mag'] - bands['i']['mag'],
        bands['i']['mag'] - bands['z']['mag'],
        bands['z']['mag'] - bands['y']['mag'],
        bands['g']['mag'] - bands['i']['mag'],
        bands['r']['mag'] - bands['z']['mag'],
        bands['g']['mag'] - bands['y']['mag'],
        bands['i']['mag'] - bands['y']['mag'],
    ]
    derived.extend(colors)
    
    # Per-band range
    for b in range(5):
        base = b * 6
        derived.append(f[base + 4] - f[base + 3])
    
    # Per-band std/err ratio
    for b in range(5):
        base = b * 6
        if f[base + 1] > 1e-10:
            derived.append(f[base + 2] / f[base + 1])
        else:
            derived.append(0.0)
    
    # Total variability
    derived.append(sum(bands[bn]['std'] for bn in band_names))
    derived.append(max(bands[bn]['std'] for bn in band_names))
    derived.append(min(bands[bn]['std'] for bn in band_names))
    
    # Mean magnitude
    derived.append(sum(bands[bn]['mag'] for bn in band_names) / 5.0)
    
    # Detection counts
    derived.append(f[30])
    derived.append(f[31])
    if f[31] > 0:
        derived.append(f[30] / f[31])
    else:
        derived.append(0.0)
    
    # Color-color
    g_r = colors[0]
    r_i = colors[1]
    i_z = colors[2]
    z_y = colors[3]
    derived.append(g_r - r_i)
    derived.append(r_i - i_z)
    derived.append(g_r - i_z)
    derived.append(r_i - z_y)
    
    # Std ratios between bands
    for bn1, bn2 in [('g','y'), ('r','y'), ('i','y'), ('g','r'), ('g','i')]:
        s1 = bands[bn1]['std']
        s2 = bands[bn2]['std']
        if s2 > 1e-10:
            derived.append(s1 / s2)
        else:
            derived.append(0.0)
    
    # Key: g_std and y_std directly
    derived.append(bands['g']['std'])
    derived.append(bands['y']['std'])
    derived.append(bands['g']['std'] / bands['y']['std'] if bands['y']['std'] > 1e-10 else 0.0)
    
    # Faintness
    derived.append(bands['g']['mag'])
    derived.append(bands['y']['mag'])
    
    # Variability significance
    if bands['g']['err'] > 1e-10:
        derived.append(bands['g']['std'] / bands['g']['err'])
    else:
        derived.append(0.0)
    
    # Multi-band variability consistency
    stds = [bands[bn]['std'] for bn in band_names]
    std_mean = sum(stds) / 5.0
    std_min = min(stds)
    std_max = max(stds)
    
    derived.append(std_min)
    
    # Count of bands with significant variability
    n_variable = sum(1 for s in stds if s > 0.05)
    derived.append(n_variable)
    
    # Product of stds
    std_product = 1.0
    for s in stds:
        std_product *= (s + 0.001)
    derived.append(std_product)
    
    # Sum of squares
    derived.append(sum(s*s for s in stds))
    
    # Harmonic mean
    harmonic = 5.0 / sum(1.0/(s + 0.001) for s in stds)
    derived.append(harmonic)
    
    # Geometric mean
    geo = std_product ** 0.2
    derived.append(geo)
    
    # Min/std_mean ratio
    derived.append(std_min / std_mean if std_mean > 1e-10 else 0.0)
    
    # Interactions
    max_std = std_max
    derived.append(g_r * max_std)
    derived.append(colors[6] * bands['g']['std'])
    
    # Non-linear
    derived.append(g_r * g_r)
    derived.append(max(colors))
    derived.append(sum(colors))
    
    # Per-band npt ratios
    for b in range(5):
        base = b * 6
        if f[31] > 0:
            derived.append(f[base + 5] / f[31])
        else:
            derived.append(0.0)
    
    # Additional variability
    derived.append(bands['g']['std'] + bands['r']['std'])
    derived.append(bands['i']['std'] + bands['z']['std'])
    
    # Range features
    derived.append(bands['g']['max'] - bands['g']['min'])
    derived.append(bands['y']['max'] - bands['y']['min'])
    
    # Log transforms
    for b in range(5):
        base = b * 6
        std_val = f[base + 2]
        if std_val > 0:
            derived.append(math.log(std_val + 0.001))
        else:
            derived.append(0.0)
    
    # Squared std for g-band
    g_std = bands['g']['std']
    derived.append(g_std * g_std)
    
    # Color * std interactions
    derived.append(colors[0] * g_std)
    derived.append(colors[6] * g_std)
    
    # Min_std * color
    derived.append(std_min * colors[6])
    derived.append(std_min * g_r)
    
    # Weighted variability
    derived.append(bands['g']['std'] * 2.0 + bands['y']['std'] * 2.0 + 
                   bands['r']['std'] + bands['i']['std'] + bands['z']['std'])
    
    # Faintness * variability interaction
    derived.append((bands['g']['mag'] - 18.0) * bands['g']['std'])
    derived.append((bands['y']['mag'] - 16.0) * bands['y']['std'])
    
    # Color * variability
    derived.append(colors[6] * std_mean)
    derived.append(g_r * std_mean)
    
    # Ratio to not-LPV typical values
    derived.append(bands['g']['std'] / 0.073)
    derived.append(bands['y']['std'] / 0.089)
    
    # Combined score
    derived.append((bands['g']['mag'] - 18.0) * (bands['g']['std'] / 0.073))
    
    # Std in each band relative to mean
    for bn in band_names:
        derived.append(bands[bn]['std'] / std_mean if std_mean > 1e-10 else 0.0)
    
    # Color gradients
    derived.append(colors[0] - colors[1])
    derived.append(colors[1] - colors[2])
    derived.append(colors[2] - colors[3])
    
    # Variability gradient
    derived.append(stds[0] - stds[4])
    derived.append(stds[1] - stds[3])
    
    # Magnitude differences
    derived.append(bands['g']['mag'] - bands['r']['mag'])
    derived.append(bands['r']['mag'] - bands['i']['mag'])
    derived.append(bands['i']['mag'] - bands['z']['mag'])
    derived.append(bands['z']['mag'] - bands['y']['mag'])
    
    # Error ratios
    for b in range(5):
        base = b * 6
        if f[base + 1] > 1e-10:
            derived.append(f[base + 1] / f[base])
        else:
            derived.append(0.0)
    
    # CRITICAL: Multi-band consistency
    derived.append(bands['g']['std'] * bands['y']['std'])
    derived.append(bands['g']['std'] + bands['y']['std'])
    derived.append(min(bands['g']['std'], bands['y']['std']))
    
    # All bands must be variable
    derived.append(min(stds))
    derived.append(std_min * std_mean)
    
    # Variability in red bands
    derived.append(bands['i']['std'] + bands['z']['std'] + bands['y']['std'])
    derived.append(min(bands['i']['std'], bands['z']['std'], bands['y']['std']))
    
    # NEW: Explicit requirement for both g AND y to be variable
    derived.append(min(bands['g']['std'], bands['y']['std']))
    derived.append(bands['g']['std'] * bands['y']['std'] * std_mean)
    
    # Count of bands with std > 0.1 (strict)
    n_strict = sum(1 for s in stds if s > 0.1)
    derived.append(n_strict)
    
    # NEW: Penalty for single-band variability
    derived.append(std_max - std_min)
    derived.append(std_max / std_min if std_min > 1e-10 else 100.0)
    
    # NEW: Require all bands to be above threshold
    n_very_strict = sum(1 for s in stds if s > 0.03)
    derived.append(n_very_strict)
    
    # NEW: Explicit penalty for low g_std
    derived.append(bands['g']['std'] - 0.05)
    derived.append(bands['g']['std'] - 0.1)
    
    # NEW: Explicit penalty for low y_std
    derived.append(bands['y']['std'] - 0.05)
    derived.append(bands['y']['std'] - 0.1)
    
    return f + derived


def _dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def _sigmoid(x):
    if x > 35:
        return 1.0
    if x < -35:
        return 0.0
    return 1.0 / (1.0 + math.exp(-x))


def _train_logistic_batch(X, y, lr=0.5, epochs=450, l2=1e-5):
    """Train logistic regression with batch gradient descent."""
    n = len(X)
    d = len(X[0])
    w = [0.0] * d
    b = 0.0
    
    for epoch in range(epochs):
        # Compute gradients over entire dataset
        grad_w = [0.0] * d
        grad_b = 0.0
        
        for i in range(n):
            xi = X[i]
            yi = y[i]
            z = _dot(w, xi) + b
            p = _sigmoid(z)
            err = p - yi
            
            grad_b += err
            for j in range(d):
                grad_w[j] += err * xi[j]
        
        # Update
        b -= lr * grad_b / n
        for j in range(d):
            w[j] -= lr * (grad_w[j] / n + l2 * w[j])
    
    return w, b


def rank(train, test):
    random.seed(42)
    
    train_features = []
    train_labels = []
    for feats, label in train:
        train_features.append(_engineer_features(feats))
        train_labels.append(label)
    
    test_features = [_engineer_features(feats) for feats in test]
    
    # Normalize using z-score
    n = len(train_features)
    d = len(train_features[0])
    
    mean = [0.0] * d
    std = [0.0] * d
    
    for row in train_features:
        for j in range(d):
            mean[j] += row[j]
    for j in range(d):
        mean[j] /= n
    
    for row in train_features:
        for j in range(d):
            std[j] += (row[j] - mean[j]) ** 2
    for j in range(d):
        std[j] = math.sqrt(std[j] / n)
        if std[j] < 1e-10:
            std[j] = 1.0
    
    train_norm = [[(row[j] - mean[j]) / std[j] for j in range(d)] for row in train_features]
    test_norm = [[(row[j] - mean[j]) / std[j] for j in range(d)] for row in test_features]
    
    # Train logistic regression with batch gradient descent
    w, b = _train_logistic_batch(train_norm, train_labels, lr=0.5, epochs=450, l2=1e-5)
    
    # Score test set
    scores = []
    for i, x in enumerate(test_norm):
        z = _dot(w, x) + b
        scores.append((z, i))
    
    scores.sort(key=lambda x: -x[0])
    ranking = [idx for _, idx in scores]
    
    return ranking
