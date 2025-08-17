import numpy as np
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier, plot_tree

# Load your dataset
features = np.load("dl_features.npy")   # (9114, 3696)
labels = np.load("dl_labels.npy")

# Train Decision Tree (sklearn)
clf = DecisionTreeClassifier(criterion="entropy", max_depth=3)
clf.fit(features[:, :20], labels)  # use 20 features for visualization

# Plot the tree
plt.figure(figsize=(14, 8))
plot_tree(clf,
          filled=True,
          feature_names=[f"f{i}" for i in range(20)],
          class_names=np.unique(labels),
          rounded=True,
          fontsize=8)
plt.title("Decision Tree Visualization (A6)")
plt.show()
