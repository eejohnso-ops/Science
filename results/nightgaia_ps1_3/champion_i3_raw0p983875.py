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
    
    # Cross-band colors (LPVs are very red)
    colors = [
        bands['g']['mag'] - bands['r']['mag'],
        bands['r']['mag'] - bands['i']['mag'],
        bands['i']['mag'] - bands['z']['mag'],
        bands['z']['mag'] - bands['y']['mag'],
        bands['g']['mag'] - bands['i']['mag'],
        bands['r']['mag'] - bands['z']['mag'],
        bands['g']['mag'] - bands['y']['mag'],
        bands['i']['mag'] - bands['y']['mag'],
        bands['g']['mag'] - bands['z']['mag'],
        bands['r']['mag'] - bands['y']['mag'],
    ]
    derived.extend(colors)
    
    # Per-band amplitude (range)
    for b in range(5):
        base = b * 6
        rng = f[base + 4] - f[base + 3]
        derived.append(rng)
    
    # Per-band std/err ratio (significance of variability)
    for b in range(5):
        base = b * 6
        if f[base + 1] > 1e-10:
            derived.append(f[base + 2] / f[base + 1])
        else:
            derived.append(0.0)
    
    # Per-band amplitude-to-error ratio
    for b in range(5):
        base = b * 6
        rng = f[base + 4] - f[base + 3]
        if f[base + 1] > 1e-10:
            derived.append(rng / f[base + 1])
        else:
            derived.append(0.0)
    
    # Total variability across bands
    stds = [bands[bn]['std'] for bn in band_names]
    derived.append(sum(stds))
    derived.append(max(stds))
    derived.append(min(stds))
    derived.append(stds[0] + stds[4])  # g + y std
    
    # Color variability proxy
    derived.append((bands['g']['max'] - bands['g']['min']) - (bands['y']['max'] - bands['y']['min']))
    derived.append((bands['r']['max'] - bands['r']['min']) - (bands['y']['max'] - bands['y']['min']))
    
    # Mean magnitude (brightness)
    mags = [bands[bn]['mag'] for bn in band_names]
    derived.append(sum(mags) / 5.0)
    derived.append(mags[0])  # g mag
    derived.append(mags[4])  # y mag
    
    # Detection counts
    derived.append(f[30])  # nstackdetections
    derived.append(f[31])  # ndetections
    
    if f[31] > 0:
        derived.append(f[30] / f[31])
    else:
        derived.append(0.0)
    
    # Color-color features
    g_r = bands['g']['mag'] - bands['r']['mag']
    r_i = bands['r']['mag'] - bands['i']['mag']
    i_z = bands['i']['mag'] - bands['z']['mag']
    z_y = bands['z']['mag'] - bands['y']['mag']
    derived.append(g_r - r_i)
    derived.append(r_i - i_z)
    derived.append(g_r - i_z)
    derived.append(r_i - z_y)
    derived.append(i_z - z_y)
    
    # Std ratios between bands (LPVs have wavelength-dependent amplitudes)
    for bn1, bn2 in [('g','y'), ('r','y'), ('i','y'), ('g','r'), ('g','i'), ('r','i'), ('z','y')]:
        s1 = bands[bn1]['std']
        s2 = bands[bn2]['std']
        if s2 > 1e-10:
            derived.append(s1 / s2)
        else:
            derived.append(0.0)
    
    # Non-linear features
    derived.append(g_r * g_r)
    derived.append(max(colors))
    derived.append(sum(colors))
    
    # Interaction: color * amplitude
    max_std = max(stds)
    derived.append(max(colors) * max_std)
    derived.append(g_r * max_std)
    derived.append(colors[6] * max_std)  # g-y * max_std
    
    # Per-band npt ratios
    for b in range(5):
        base = b * 6
        if f[31] > 0:
            derived.append(f[base + 5] / f[31])
        else:
            derived.append(0.0)
    
    # Wavelength-dependent amplitude pattern (LPV signature)
    derived.append(stds[4] - stds[0])  # y_std - g_std
    derived.append(stds[3] - stds[0])  # z_std - g_std
    derived.append(stds[2] - stds[0])  # i_std - g_std
    
    # Log features for magnitude
    for m in mags:
        derived.append(m * m)
    
    # Error ratios (data quality)
    for b in range(5):
        base = b * 6
        if f[base + 2] > 1e-10:
            derived.append(f[base + 1] / f[base + 2])
        else:
            derived.append(0.0)
    
    return f + derived


def _dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def _sigmoid(x):
    if x > 35:
        return 1.0
    if x < -35:
        return 0.0
    return 1.0 / (1.0 + math.exp(-x))


def _train_logistic(X, y, lr=0.05, epochs=30, l2=1e-4):
    """Train logistic regression with L2 regularization."""
    n = len(X)
    d = len(X[0])
    w = [0.0] * d
    b = 0.0
    
    for epoch in range(epochs):
        indices = list(range(n))
        random.shuffle(indices)
        
        grad_w = [0.0] * d
        grad_b = 0.0
        
        for idx in indices:
            xi = X[idx]
            yi = y[idx]
            z = _dot(w, xi) + b
            p = _sigmoid(z)
            err = p - yi
            
            grad_b += err
            for j in range(d):
                grad_w[j] += err * xi[j]
        
        scale = lr / n
        b -= scale * grad_b
        for j in range(d):
            w[j] -= scale * (grad_w[j] + l2 * w[j])
    
    return w, b


def _normalize_stats(X):
    """Compute mean and std for normalization."""
    n = len(X)
    d = len(X[0])
    mean = [0.0] * d
    std = [0.0] * d
    
    for row in X:
        for j in range(d):
            mean[j] += row[j]
    for j in range(d):
        mean[j] /= n
    
    for row in X:
        for j in range(d):
            std[j] += (row[j] - mean[j]) ** 2
    for j in range(d):
        std[j] = math.sqrt(std[j] / n)
        if std[j] < 1e-10:
            std[j] = 1.0
    
    return mean, std


def _apply_normalize(X, mean, std):
    """Apply z-score normalization."""
    return [[(row[j] - mean[j]) / std[j] for j in range(len(row))] for row in X]


def rank(train, test):
    random.seed(42)
    
    # Engineer features
    train_features = []
    train_labels = []
    for feats, label in train:
        train_features.append(_engineer_features(feats))
        train_labels.append(label)
    
    test_features = [_engineer_features(feats) for feats in test]
    
    # Normalize
    mean, std = _normalize_stats(train_features)
    train_norm = _apply_normalize(train_features, mean, std)
    test_norm = _apply_normalize(test_features, mean, std)
    
    # Train logistic regression - more epochs for better convergence
    w, b = _train_logistic(train_norm, train_labels, lr=0.1, epochs=40, l2=1e-5)
    
    # Score test set
    scores = []
    for i, x in enumerate(test_norm):
        z = _dot(w, x) + b
        scores.append((z, i))
    
    # Sort by score descending
    scores.sort(key=lambda x: -x[0])
    ranking = [idx for _, idx in scores]
    
    return ranking
