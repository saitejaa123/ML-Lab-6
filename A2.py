import numpy as np
from collections import Counter

# Entropy helper 
def equal_width_binning(values, num_bins=4):
    bins = np.linspace(values.min(), values.max(), num_bins+1)
    binned = np.digitize(values, bins) - 1
    binned[binned == num_bins] = num_bins-1
    return binned


def calculate_gini(values):
    total = len(values)
    counts = Counter(values)
    gini = 1.0
    for count in counts.values():
        p = count / total
        gini -= p ** 2
    return gini


features = np.load("dl_features.npy")   # shape (9114, 3696)
labels = np.load("dl_labels.npy")       # shape (9114,)

# ---------- Step 3: Dataset Gini ----------
dataset_gini = calculate_gini(labels)
print("Gini Index of dataset (labels):", dataset_gini)

#  Feature Gini after binning 
feature_col = features[:, 0]  
binned_feature = equal_width_binning(feature_col, num_bins=4)

feature_gini = calculate_gini(binned_feature)
print("Gini Index of feature[0] after binning:", feature_gini)
