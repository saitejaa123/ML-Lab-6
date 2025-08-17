import numpy as np
from collections import Counter

# ---------- Step 1: Entropy function ----------
def calculate_entropy(values):
    total = len(values)
    counts = Counter(values)
    entropy = 0.0
    for count in counts.values():
        p = count / total
        entropy -= p * np.log2(p)
    return entropy

# ---------- Step 2: Equal Width Binning ----------
def equal_width_binning(values, num_bins=4):
    bins = np.linspace(values.min(), values.max(), num_bins+1)
    binned = np.digitize(values, bins) - 1   # get bin index
    binned[binned == num_bins] = num_bins-1  # fix right edge
    return binned

# ---------- Step 3: Load your dataset ----------
features = np.load("dl_features.npy")  # shape (9114, 3696)
labels = np.load("dl_labels.npy")      # shape (9114,)

# ---------- Step 4: Dataset label entropy ----------
dataset_entropy = calculate_entropy(labels)
print("Entropy of dataset (labels):", dataset_entropy)

# ---------- Step 5: Example feature entropy ----------
# Pick the first feature column
feature_col = features[:, 0]

# Apply equal width binning
binned_feature = equal_width_binning(feature_col, num_bins=4)

# Entropy of this feature (now categorical)
feature_entropy = calculate_entropy(binned_feature)
print("Entropy of feature[0] after binning:", feature_entropy)
