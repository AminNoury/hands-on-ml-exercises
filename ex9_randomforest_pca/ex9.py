"""
Chapter 8 - Exercise 9: Random Forest on MNIST with and without PCA
-------------------------------------------------------------------
Requirements: pip install numpy matplotlib scikit-learn "pandas<3"
Run:          python ex9.py   (or paste into a Jupyter / Google Colab cell)

Dataset: MNIST (70,000 images, 784 features), downloaded automatically by
scikit-learn from OpenML: https://www.openml.org/d/554  (mnist_784)

Output: printed timings/accuracies + ex9_comparison.png (next to this file)
The figure window opens for a few seconds and closes automatically, so the
script never blocks waiting for you to close it.
"""
import time
from pathlib import Path

import matplotlib.pyplot as plt
from sklearn.datasets import fetch_openml
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier

# How long (in seconds) each figure stays on screen before closing itself
SHOW_SECONDS = 3

# Folder where the figure is saved (next to this script, or the current
# folder when the code is pasted into a notebook cell)
try:
    OUT = Path(__file__).resolve().parent
except NameError:
    OUT = Path.cwd()


def show_briefly(fig, seconds=SHOW_SECONDS):
    """Show a figure for a few seconds, then close it without blocking."""
    plt.show(block=False)
    plt.pause(seconds)
    plt.close(fig)


# ---------------------------------------------------------------
# 1) Load MNIST and split: first 60,000 for training, last 10,000 for test
# ---------------------------------------------------------------
X, y = fetch_openml("mnist_784", version=1, return_X_y=True, as_frame=False)
print("MNIST loaded:", X.shape)
X_train, X_test = X[:60000], X[60000:]
y_train, y_test = y[:60000], y[60000:]

# ---------------------------------------------------------------
# 2) Baseline: Random Forest on the original 784 features
# ---------------------------------------------------------------
rnd_clf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
t0 = time.perf_counter()
rnd_clf.fit(X_train, y_train)
train_time_full = time.perf_counter() - t0
acc_full = rnd_clf.score(X_test, y_test)
print(f"[No PCA]   train time = {train_time_full:.1f} s | accuracy = {acc_full:.4f}")

# ---------------------------------------------------------------
# 3) PCA keeping 95% of the variance
#    IMPORTANT: fit PCA on the training set ONLY; only transform the test
#    set (otherwise information leaks from the test data into training).
# ---------------------------------------------------------------
pca = PCA(n_components=0.95, random_state=42)
t0 = time.perf_counter()
X_train_reduced = pca.fit_transform(X_train)
pca_time = time.perf_counter() - t0
X_test_reduced = pca.transform(X_test)
print(f"PCA kept {pca.n_components_} components (from 784) in {pca_time:.1f} s")

# ---------------------------------------------------------------
# 4) Random Forest on the reduced dataset
# ---------------------------------------------------------------
rnd_clf_pca = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
t0 = time.perf_counter()
rnd_clf_pca.fit(X_train_reduced, y_train)
train_time_pca = time.perf_counter() - t0
acc_pca = rnd_clf_pca.score(X_test_reduced, y_test)
print(f"[With PCA] train time = {train_time_pca:.1f} s | accuracy = {acc_pca:.4f}")
print(f"Slowdown factor (training only): {train_time_pca / train_time_full:.2f}x")
print(f"Total with PCA time included:    {train_time_pca + pca_time:.1f} s")

# ---------------------------------------------------------------
# 5) Bar charts: training time and test accuracy
# ---------------------------------------------------------------
labels = ["Without PCA", "With PCA (95%)"]
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
ax1.bar(labels, [train_time_full, train_time_pca], color=["#4c78a8", "#f58518"])
ax1.set_ylabel("Training time (s)")
ax1.set_title("Random Forest training time")
ax2.bar(labels, [acc_full * 100, acc_pca * 100], color=["#4c78a8", "#f58518"])
ax2.set_ylabel("Test accuracy (%)")
ax2.set_ylim(90, 100)
ax2.set_title("Random Forest test accuracy")
plt.tight_layout()
plt.savefig(OUT / "ex9_comparison.png", dpi=120, bbox_inches="tight")
show_briefly(fig)
print("Done. Saved:", OUT / "ex9_comparison.png")