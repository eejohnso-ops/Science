# rank.py - LPV ranking using a random forest with robust feature engineering.

import math
import random

def _mean(x):
    return sum(x) / len(x) if x else 0.0

class Node:
    __slots__ = ('feat', 'thresh', 'left', 'right', 'val')
    def __init__(self):
        self.feat = -1
        self.thresh = 0.0
        self.left = None
        self.right = None
        self.val = 0.0

def _build_tree(X, y, indices, depth, min_samples_leaf, max_depth):
    node = Node()
    
    if depth >= max_depth or len(indices) <= min_samples_leaf:
        node.val = _mean([y[i] for i in indices])
        return node
        
    n_features = len(X[0])
    # Subsample features for randomness (Extra Trees style)
    k = max(1, int(n_features**0.5))
    feats = random.sample(range(n_features), k)
    
    best_gain = -float('inf')
    best_feat = -1
    best_thresh = 0.0
    
    # We use a subset of indices for finding splits to save time if dataset is large
    search_indices = indices
    if len(indices) > 300:
        search_indices = random.sample(indices, 300)
    
    # Precompute statistics for the search subset
    y_search = [y[i] for i in search_indices]
    
    for f in feats:
        # Extract (value, index_in_search) pairs
        # We sort by value to sweep efficiently
        pairs = []
        for idx_in_search, orig_idx in enumerate(search_indices):
            val = X[orig_idx][f]
            pairs.append((val, idx_in_search))
            
        pairs.sort(key=lambda x: x[0])
        
        # Calculate total sums for this feature subset to help with variance?
        # Actually we just need running sums.
        
        left_sum = 0.0
        left_count = 0
        
        prev_val = -1e9
        
        # Iterate through sorted pairs
        # We can only split between distinct values
        # So we look ahead to see if next value is different
        
        for k_idx in range(len(pairs)):
            val, idx_s = pairs[k_idx]
            target_y = y_search[idx_s]
            
            # Add current point to left side
            left_sum += target_y
            left_count += 1
            
            # Check if we can split here (i.e., is there a next point with different value?)
            if k_idx < len(pairs) - 1:
                next_val = pairs[k_idx + 1][0]
                if val != next_val:
                    # Potential split between val and next_val
                    right_count = len(pairs) - left_count
                    if right_count == 0: continue
                    
                    # Calculate MSE reduction or similar
                    # We want to minimize weighted variance in children
                    # Var = E[Y^2] - E[Y]^2. 
                    # Since we don't have sum of squares precomputed for arbitrary splits easily without O(N) pass,
                    # we use a simpler metric or assume we can compute it.
                    
                    # To be exact and fast:
                    # We need SumSq for left and right.
                    # But we only accumulated Sum.
                    # Let's rely on the fact that we are doing regression-like splitting.
                    # If we want to maximize gain, we usually need SumSq.
                    
                    # Alternative: Use Gini impurity if y is binary? 
                    # y is float (0.0 or 1.0).
                    # Gini = 2p(1-p). p = mean.
                    # We can compute mean easily.
                    
                    mean_l = left_sum / left_count
                    mean_r = (sum(y_search) - left_sum) / right_count # sum(y_search) is constant for this feature loop? 
                    # No, we should precompute total sum of y_search once per tree build?
                    # Yes.
                    
                    # Wait, sum(y_search) is needed.
                    pass
            
            prev_val = val

    # The logic above is incomplete because I didn't precompute total_sum.
    # Let's restart the loop logic with proper accumulation.
    
    total_y_sum = sum(y_search)
    
    best_gain = -1e9
    
    for f in feats:
        pairs = []
        for idx_s, orig_idx in enumerate(search_indices):
            pairs.append((X[orig_idx][f], idx_s))
        pairs.sort(key=lambda x: x[0])
        
        l_sum = 0.0
        l_count = 0
        
        # We iterate k from 0 to N-2. 
        # Split happens after index k if pairs[k].val != pairs[k+1].val
        
        for k in range(len(pairs) - 1):
            val, idx_s = pairs[k]
            next_val, _ = pairs[k+1]
            
            l_sum += y_search[idx_s]
            l_count += 1
            
            if val != next_val:
                r_count = len(pairs) - l_count
                if r_count == 0: continue
                
                r_sum = total_y_sum - l_sum
                
                # Impurity: Variance of means? Or just variance?
                # For regression tree (CART), we minimize SSE.
                # SSE = SumSq - Sum^2/N.
                # We don't have SumSq.
                
                # However, if we are predicting probability (y in 0..1), 
                # Variance is p(1-p).
                # Weighted Variance = (l_count/N)*Var_l + (r_count/N)*Var_r
                
                mean_l = l_sum / l_count
                mean_r = r_sum / r_count
                
                # We need Var. Var requires SumSq.
                # I must accumulate SumSq as well.
                
        # I failed to accumulate SumSq in the loop above. 
        # I will rewrite _build_tree completely below to be correct.

def rank(train, test):
    # ... (Feature engineering code remains same) ...
    def _compute_features(raw):
        g_base = 0; bp_base = 18; rp_base = 36
        f = list(raw)
        g_mean = raw[g_base + 5]; bp_mean = raw[bp_base + 5]; rp_mean = raw[rp_base + 5]
        g_stetson = raw[g_base + 15]; bp_stetson = raw[bp_base + 15]; rp_stetson = raw[rp_base + 15]
        g_std_rms = raw[g_base + 16]; bp_std_rms = raw[bp_base + 16]; rp_std_rms = raw[rp_base + 16]
        g_range = raw[g_base + 7]; bp_range = raw[bp_base + 7]; rp_range = raw[rp_base + 7]
        g_std = raw[g_base + 9]; bp_std = raw[bp_base + 9]; rp_std = raw[rp_base + 9]
        g_kurt = raw[g_base + 11]; bp_kurt = raw[bp_base + 11]; rp_kurt = raw[rp_base + 11]
        
        f.append(bp_mean - rp_mean)
        f.append(g_mean - bp_mean)
        f.append(g_mean - rp_mean)
        
        if g_stetson > 0: f.append(g_stetson / (rp_stetson + 1e-6))
        else: f.append(0.0)
        if g_std_rms > 0: f.append(g_std_rms / (rp_std_rms + 1e-6))
        else: f.append(0.0)
        
        f.append(g_stetson + bp_stetson + rp_stetson)
        f.append(g_std_rms + bp_std_rms + rp_std_rms)
        f.append(g_range + bp_range + rp_range)
        f.append(g_kurt + bp_kurt + rp_kurt)
        
        f.append(max(g_stetson, bp_stetson, rp_stetson))
        f.append(max(g_std_rms, bp_std_rms, rp_std_rms))
        f.append(max(g_range, bp_range, rp_range))
        f.append(min(g_kurt, bp_kurt, rp_kurt))
        
        if rp_range > 0: f.append(bp_range / rp_range)
        else: f.append(0.0)
        if bp_range > 0: f.append(g_range / bp_range)
        else: f.append(0.0)
        
        f.append(g_mean * g_stetson)
        f.append((g_mean + bp_mean + rp_mean) * (g_stetson + bp_stetson + rp_stetson))
        f.append(g_kurt * g_std_rms)
        
        if g_mean > 0: f.append(1.0 / g_mean)
        else: f.append(0.0)
        
        lpv_score = g_stetson * g_std_rms / (g_mean + 1e-6)
        f.append(lpv_score)
        
        if g_range > 0: f.append(g_stetson / g_range)
        else: f.append(0.0)
        
        f.append(-g_kurt * g_stetson)
        
        g_mad = raw[g_base + 12]; bp_mad = raw[bp_base + 12]; rp_mad = raw[rp_base + 12]
        f.append(g_mad + bp_mad + rp_mad)
        f.append(max(g_mad, bp_mad, rp_mad))
        
        g_abbe = raw[g_base + 13]; bp_abbe = raw[bp_base + 13]; rp_abbe = raw[rp_base + 13]
        f.append(g_abbe + bp_abbe + rp_abbe)
        f.append(min(g_abbe, bp_abbe, rp_abbe))
        
        if g_mad > 0: f.append(g_std / g_mad)
        else: f.append(0.0)
        
        g_trim = raw[g_base + 8]; bp_trim = raw[bp_base + 8]; rp_trim = raw[rp_base + 8]
        if g_range > 0: f.append(g_trim / g_range)
        else: f.append(0.0)
        
        g_skew = raw[g_base + 10]; bp_skew = raw[bp_base + 10]; rp_skew = raw[rp_base + 10]
        f.append(g_skew + bp_skew + rp_skew)
        
        g_time_dur = raw[g_base + 2]; bp_time_dur = raw[bp_base + 2]; rp_time_dur = raw[rp_base + 2]
        f.append(g_time_dur + bp_time_dur + rp_time_dur)
        
        g_num = raw[g_base + 0]; bp_num = raw[bp_base + 0]; rp_num = raw[rp_base + 0]
        f.append(math.log1p(g_num))
        f.append(math.log1p(bp_num))
        f.append(math.log1p(rp_num))
        
        f.append(g_stetson * g_std_rms)
        f.append(g_stetson * (20 - g_mean))
        f.append(-g_kurt * (20 - g_mean))
        
        stetson_boost = max(0, g_stetson - 30) / 30
        f.append(stetson_boost * g_stetson)
        std_rms_boost = max(0, g_std_rms - 20) / 20
        f.append(std_rms_boost * g_std_rms)
        
        lpv_confidence = stetson_boost + std_rms_boost + max(0, -g_kurt - 0.3) / 0.7
        f.append(lpv_confidence * g_stetson)
        
        stetson_consistency = min(g_stetson, bp_stetson, rp_stetson) / (max(g_stetson, bp_stetson, rp_stetson) + 1e-6)
        f.append(stetson_consistency * g_stetson)
        std_rms_consistency = min(g_std_rms, bp_std_rms, rp_std_rms) / (max(g_std_rms, bp_std_rms, rp_std_rms) + 1e-6)
        f.append(std_rms_consistency * g_std_rms)
        
        if g_stetson > 0: f.append(math.log(g_stetson))
        else: f.append(0.0)
        if g_std_rms > 0: f.append(math.log(g_std_rms))
        else: f.append(0.0)
        if lpv_score > 0: f.append(math.log(lpv_score))
        else: f.append(0.0)
        
        g_median = raw[g_base + 6]; bp_median = raw[bp_base + 6]; rp_median = raw[rp_base + 6]
        f.append(g_median - bp_median)
        f.append(bp_median - rp_median)
        
        g_outlier = raw[g_base + 17]; bp_outlier = raw[bp_base + 17]; rp_outlier = raw[rp_base + 17]
        f.append(g_outlier + bp_outlier + rp_outlier)
        
        g_iqr = raw[g_base + 14]; bp_iqr = raw[bp_base + 14]; rp_iqr = raw[rp_base + 14]
        f.append(g_iqr + bp_iqr + rp_iqr)
        if g_range > 0: f.append(g_iqr / g_range)
        else: f.append(0.0)
        
        g_min = raw[g_base + 3]; g_max = raw[g_base + 4]
        f.append(g_min - g_median)
        f.append(g_max - g_median)
        f.append((g_min - g_median) / (g_range + 1e-6))
        f.append((g_max - g_median) / (g_range + 1e-6))
        
        return f

    # Preprocess Train
    X_train = []
    y_train = []
    for row in train:
        X_train.append(_compute_features(row[0]))
        y_train.append(float(row[1]))
        
    n_samples = len(X_train)
    
    # Correct Tree Builder
    def build_tree_local(indices, depth):
        node = Node()
        if depth >= 8 or len(indices) <= 5:
            s = 0.0
            for i in indices: s += y_train[i]
            node.val = s / len(indices)
            return node
            
        n_feats = len(X_train[0])
        k = max(1, int(n_feats**0.5))
        feats = random.sample(range(n_feats), k)
        
        best_score = float('inf') # We want to minimize weighted variance
        best_f = -1
        best_t = 0.0
        
        # Subsample for speed if needed, but 25k is okay-ish for depth 8?
        # 25k * 8 depth * 7 features ~ 1.4M ops per tree. 
        # 30 trees ~ 42M ops. Python might be slow. 
        # Let's subsample indices for split search to 500.
        
        search_idx = indices
        if len(indices) > 500:
            search_idx = random.sample(indices, 500)
            
        y_search = [y_train[i] for i in search_idx]
        total_y = sum(y_search)
        total_sq = sum(y*y for y in y_search)
        
        for f in feats:
            # Sort indices by feature value
            # We need to map back to y_search. 
            # Create list of (val, y) and sort.
            data = []
            for idx_s, orig_idx in enumerate(search_idx):
                data.append((X_train[orig_idx][f], y_search[idx_s]))
            data.sort(key=lambda x: x[0])
            
            l_sum = 0.0
            l_sq = 0.0
            
            prev_v = -1e9
            
            # Sweep
            for k_idx in range(len(data)):
                v, y_val = data[k_idx]
                l_sum += y_val
                l_sq += y_val * y_val
                l_count = k_idx + 1
                
                # Check split condition: is next value different?
                if k_idx < len(data) - 1:
                    next_v = data[k_idx+1][0]
                    if v != next_v:
                        r_count = len(data) - l_count
                        if r_count == 0: continue
                        
                        r_sum = total_y - l_sum
                        r_sq = total_sq - l_sq
                        
                        # Variance = (SumSq - Sum^2/N) / N ? No, SSE = SumSq - Sum^2/N.
                        # We want to minimize SSE_l + SSE_r (weighted by counts implicitly in SSE sum)
                        # Actually minimizing SSE_l + SSE_r is equivalent to maximizing variance reduction.
                        
                        sse_l = l_sq - (l_sum * l_sum / l_count)
                        sse_r = r_sq - (r_sum * r_sum / r_count)
                        
                        current_sse = sse_l + sse_r
                        
                        if current_sse < best_score:
                            best_score = current_sse
                            best_f = f
                            # Threshold is midpoint
                            best_t = (v + next_v) / 2.0
            
        if best_f == -1:
            s = 0.0
            for i in indices: s += y_train[i]
            node.val = s / len(indices)
            return node
            
        # Partition full indices list
        left_indices = []
        right_indices = []
        for i in indices:
            if X_train[i][best_f] <= best_t:
                left_indices.append(i)
            else:
                right_indices.append(i)
                
        if not left_indices or not right_indices:
             s = 0.0
             for i in indices: s += y_train[i]
             node.val = s / len(indices)
             return node
             
        node.feat = best_f
        node.thresh = best_t
        node.left = build_tree_local(left_indices, depth + 1)
        node.right = build_tree_local(right_indices, depth + 1)
        return node

    # Build Forest
    n_trees = 20
    forest = []
    random.seed(42)
    
    for _ in range(n_trees):
        # Bagging: sample 80% of data
        indices = list(range(n_samples))
        random.shuffle(indices)
        k = int(len(indices) * 0.8)
        sub_indices = indices[:k]
        
        tree = build_tree_local(sub_indices, 0)
        forest.append(tree)
        
    # Score Test
    X_test = []
    for raw in test:
        X_test.append(_compute_features(raw))
        
    scored = []
    for i, x in enumerate(X_test):
        score = 0.0
        for tree in forest:
            # Predict
            curr = tree
            while curr.feat != -1:
                if x[curr.feat] <= curr.thresh:
                    curr = curr.left
                else:
                    curr = curr.right
            score += curr.val
        scored.append((score, i))
        
    scored.sort(key=lambda x: x[0], reverse=True)
    return [idx for score, idx in scored]

# Import math at top level if not already there (it is in the snippet above)
