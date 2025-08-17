import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.utils import resample
from collections import Counter

# ---------------- Load dataset ----------------
features = np.load("dl_features.npy")
labels = np.load("dl_labels.npy")

print("Original class distribution:", Counter(labels))

# ---------------- Undersample to min class size ----------------
def undersample_to_min(X, y):
    classes, counts = np.unique(y, return_counts=True)
    min_count = min(counts)   # smallest class size (739)

    X_bal, y_bal = [], []

    for cls in classes:
        idx = np.where(y == cls)[0]
        X_cls, y_cls = X[idx], y[idx]

        X_down, y_down = resample(
            X_cls, y_cls,
            replace=False,
            n_samples=min_count,
            random_state=42
        )

        X_bal.append(X_down)
        y_bal.append(y_down)

    return np.vstack(X_bal), np.hstack(y_bal)

features_bal, labels_bal = undersample_to_min(features, labels)

print("Balanced class distribution:", Counter(labels_bal))
print("Balanced dataset shape:", features_bal.shape)

# ---------------- Encode string labels ----------------
le = LabelEncoder()
y = le.fit_transform(labels_bal)

# ---------------- Select two features for visualization ----------------
f1, f2 = 75, 411   # you can change these indices
X = features_bal[:, [f1, f2]]

# ---------------- Train Decision Tree ----------------
clf = DecisionTreeClassifier(criterion="entropy", max_depth=3, random_state=42)
clf.fit(X, y)

# ---------------- Create mesh grid ----------------
x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
xx, yy = np.meshgrid(np.linspace(x_min, x_max, 300),
                     np.linspace(y_min, y_max, 300))

# ---------------- Predict on grid ----------------
Z = clf.predict(np.c_[xx.ravel(), yy.ravel()])
Z = Z.reshape(xx.shape)

# ---------------- Plot ----------------
plt.figure(figsize=(8, 6))
plt.contourf(xx, yy, Z, alpha=0.3,
             cmap=ListedColormap(['#FFAAAA','#AAFFAA','#AAAAFF','#FFD580','#A9A9FF']))
plt.scatter(X[:, 0], X[:, 1], c=y, edgecolor='k',
            cmap=ListedColormap(['#FF0000','#00FF00','#0000FF','#FFA500','#000080']))
plt.xlabel(f"Feature {f1}")
plt.ylabel(f"Feature {f2}")
plt.title(f"Decision Boundary using Features {f1} & {f2}")
plt.show()
