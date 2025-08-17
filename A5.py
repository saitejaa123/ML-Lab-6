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

def bin_feature(values, num_bins=4, strategy="uniform"):
    if strategy == "uniform":  # Equal width
        bins = np.linspace(values.min(), values.max(), num_bins+1)
    elif strategy == "quantile":  # Equal frequency
        bins = np.percentile(values, np.linspace(0, 100, num_bins+1))
    else:
        raise ValueError("Unknown strategy")
    binned = np.digitize(values, bins) - 1
    binned[binned == num_bins] = num_bins-1
    return binned

def information_gain(features, labels, num_bins=4, strategy="uniform"):
    base_entropy = calculate_entropy(labels)
    ig_scores = []

    for col in range(features.shape[1]):
        binned = bin_feature(features[:, col], num_bins, strategy)
        total = len(labels)
        weighted_entropy = 0.0
        for val in np.unique(binned):
            subset_labels = labels[binned == val]
            weighted_entropy += (len(subset_labels)/total) * calculate_entropy(subset_labels)
        ig_scores.append(base_entropy - weighted_entropy)
    
    best_feature = np.argmax(ig_scores)
    return best_feature, ig_scores[best_feature]

# ---------- Decision Tree Node ----------
class DecisionTreeNode:
    def __init__(self, feature=None, children=None, label=None):
        self.feature = feature      # feature index
        self.children = children or {}
        self.label = label          # leaf class

# ---------- Build Decision Tree ----------
def build_tree(features, labels, depth=0, max_depth=5, num_bins=4, strategy="uniform"):
    # Stop if pure node or depth limit
    if len(set(labels)) == 1:
        return DecisionTreeNode(label=labels[0])
    if features.shape[1] == 0 or depth == max_depth:
        most_common = Counter(labels).most_common(1)[0][0]
        return DecisionTreeNode(label=most_common)

    # Select best feature
    best_feat, best_ig = information_gain(features, labels, num_bins, strategy)
    node = DecisionTreeNode(feature=best_feat)

    # Split dataset by bins
    binned = bin_feature(features[:, best_feat], num_bins, strategy)
    for val in np.unique(binned):
        idx = (binned == val)
        child = build_tree(features[idx], labels[idx], depth+1, max_depth, num_bins, strategy)
        node.children[val] = child
    
    return node

# ---------- Example Run ----------
if __name__ == "__main__":
    features = np.load("dl_features.npy")   # shape (9114, 3696)
    labels = np.load("dl_features.npy")       # shape (9114,)

    tree = build_tree(features[:, :20], labels, max_depth=3)  # limit to 20 features for speed
    print("Decision Tree built with depth=3")
    print("Root feature index:", tree.feature)
