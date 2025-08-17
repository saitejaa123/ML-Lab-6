import numpy as np
from collections import Counter

# ---------- Helper Functions ----------
def calculate_entropy(values):
    total = len(values)
    counts = Counter(values)
    entropy = 0.0
    for count in counts.values():
        p = count / total
        entropy -= p * np.log2(p)
    return entropy

def equal_width_binning(values, num_bins=4):
    bins = np.linspace(values.min(), values.max(), num_bins+1)
    binned = np.digitize(values, bins) - 1
    binned[binned == num_bins] = num_bins-1
    return binned

def information_gain(features, labels, num_bins=4):
    base_entropy = calculate_entropy(labels)
    ig_scores = []

    for col in range(features.shape[1]):
        binned = equal_width_binning(features[:, col], num_bins)
        
        # Weighted entropy after split
        total = len(labels)
        unique_vals = np.unique(binned)
        weighted_entropy = 0.0
        for val in unique_vals:
            subset_labels = labels[binned == val]
            weighted_entropy += (len(subset_labels)/total) * calculate_entropy(subset_labels)
        
        ig = base_entropy - weighted_entropy
        ig_scores.append(ig)
    
    best_feature = np.argmax(ig_scores)
    return best_feature, ig_scores[best_feature]

# ---------- Load Dataset 
features = np.load("dl_features.npy")   # (9114, 3696)
labels = np.load("dl_labels.npy")       # (9114,)

# Find Best Root Node 
best_feat, best_ig = information_gain(features, labels, num_bins=4)
print("Best root node feature index:", best_feat)
print("Information Gain of this feature:", best_ig)
