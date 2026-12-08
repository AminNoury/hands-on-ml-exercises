"""
Chapter 8 - Exercise 10: t-SNE (and PCA, LLE, MDS) visualization of MNIST
-------------------------------------------------------------------------
Requirements: pip install numpy matplotlib scikit-learn "pandas<3"
Run:          python ex10.py   (or paste into a Jupyter / Google Colab cell)

Dataset: MNIST (70,000 images, 784 features), downloaded automatically by
scikit-learn from OpenML: https://www.openml.org/d/554  (mnist_784)
A random subset of 2,000 images is used (t-SNE, LLE and especially MDS are
slow on all 70,000 images).

Output (saved next to this file):
  ex10_scatter.png, ex10_labels.png, ex10_images.png  -> each figure alone
  ex10_all.png                                        -> everything together
At the end, ONE window opens with all figures, each section framed and
separated by lines. Close it to end the program.
"""
import time
from pathlib import Path
from typing import Any

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.offsetbox import AnnotationBbox, OffsetImage
from sklearn.datasets import fetch_openml
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE, LocallyLinearEmbedding, MDS

# Folder where figures are saved (next to this script, or the current
# folder when the code is pasted into a notebook cell)
try:
    OUT = Path(__file__).resolve().parent
except NameError:
    OUT = Path.cwd()

CMAP = plt.get_cmap("tab10")
SECTION_STYLE: dict[str, Any] = {"edgecolor": "#b0b0b0", "linewidth": 1.5,
                                 "facecolor": "white", "frameon": True}
SECTION_TITLE: dict[str, Any] = {"fontsize": 15, "fontweight": "bold"}

# ---------------------------------------------------------------
# 1) Load MNIST and take a random subset of 2,000 images
# ---------------------------------------------------------------
X, y = fetch_openml("mnist_784", version=1, return_X_y=True, as_frame=False)
y = y.astype(np.uint8)  # labels come as strings, convert to ints 0..9

rng = np.random.RandomState(42)
idx = rng.permutation(len(X))[:2000]
X_sub, y_sub = X[idx], y[idx]

# ---------------------------------------------------------------
# 2) Four dimensionality reduction algorithms, all to 2 dimensions
# ---------------------------------------------------------------
reducers = {
    "PCA": PCA(n_components=2, random_state=42),
    "LLE": LocallyLinearEmbedding(n_components=2, n_neighbors=10,
                                  random_state=42),
    "MDS": MDS(n_components=2, n_init=1, max_iter=100, init="random",
                random_state=42),
    "t-SNE": TSNE(n_components=2, init="pca", random_state=42),
}

embeddings = {}
for name, model in reducers.items():
    t0 = time.perf_counter()
    embeddings[name] = model.fit_transform(X_sub)
    print(f"{name}: {time.perf_counter() - t0:.1f} s")


# ---------------------------------------------------------------
# 3) Drawing functions (each one draws into a given figure / axes,
#    so the same code makes the single figures and the combined one)
# ---------------------------------------------------------------
def rescale(emb):
    """Scale 2D coordinates to the [0, 1] range."""
    mn, mx = emb.min(axis=0), emb.max(axis=0)
    return (emb - mn) / (mx - mn)


def draw_scatter_grid(fig):
    """2x2 colored scatter plots (one per algorithm) + one shared colorbar."""
    axes = fig.subplots(2, 2)
    scatters = []
    for ax, (name, emb) in zip(axes.ravel(), embeddings.items()):
        sc = ax.scatter(emb[:, 0], emb[:, 1], c=y_sub, cmap=CMAP,
                        vmin=-0.5, vmax=9.5, s=6, alpha=0.8)
        ax.set_title(name, fontsize=13)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_color("#dddddd")
        scatters.append(sc)
    cbar = fig.colorbar(scatters[-1], ax=axes, ticks=range(10), shrink=0.7,
                        aspect=30, pad=0.02)
    cbar.set_label("digit", fontsize=11)


def draw_labels(ax, fontsize=7):
    """t-SNE: each point drawn as its digit, colored by class."""
    emb = rescale(embeddings["t-SNE"])
    for (px, py), label in zip(emb, y_sub):
        ax.text(px, py, str(label), color=CMAP(label), ha="center",
                va="center", fontsize=fontsize, fontweight="bold")
    ax.set_xlim(-0.03, 1.03)
    ax.set_ylim(-0.03, 1.03)
    ax.axis("off")


def draw_images(ax, min_distance=0.05, zoom=0.55):
    """t-SNE: small digit images, skipping points too close to a drawn one."""
    emb = rescale(embeddings["t-SNE"])
    shown = np.array([[10.0, 10.0]])  # dummy far-away starting point
    for i in range(len(emb)):
        if np.linalg.norm(emb[i] - shown, axis=1).min() < min_distance:
            continue  # a close neighbor is already drawn
        shown = np.r_[shown, [emb[i]]]
        box = AnnotationBbox(
            OffsetImage(X_sub[i].reshape(28, 28), cmap="binary", zoom=zoom),
            emb[i], pad=0.0,
            bboxprops={"edgecolor": CMAP(y_sub[i]), "lw": 1.5},
        )
        ax.add_artist(box)
    ax.set_xlim(-0.04, 1.04)
    ax.set_ylim(-0.04, 1.04)
    ax.axis("off")


# ---------------------------------------------------------------
# 4) Save each figure on its own (no window is opened here)
# ---------------------------------------------------------------
fig = plt.figure(figsize=(12, 10), layout="constrained")
draw_scatter_grid(fig)
fig.suptitle("MNIST in 2D: PCA, LLE, MDS and t-SNE", **SECTION_TITLE)
fig.savefig(OUT / "ex10_scatter.png", dpi=110, bbox_inches="tight")
plt.close(fig)

fig, ax = plt.subplots(figsize=(10, 8), layout="constrained")
draw_labels(ax, fontsize=9)
ax.set_title("t-SNE: digits as labels", **SECTION_TITLE)
fig.savefig(OUT / "ex10_labels.png", dpi=110, bbox_inches="tight")
plt.close(fig)

fig, ax = plt.subplots(figsize=(12, 10), layout="constrained")
draw_images(ax, min_distance=0.04, zoom=0.5)
ax.set_title("t-SNE: digit images", **SECTION_TITLE)
fig.savefig(OUT / "ex10_images.png", dpi=110, bbox_inches="tight")
plt.close(fig)

# ---------------------------------------------------------------
# 5) Everything together in ONE window, each section framed:
#      +----------------------+-----------------+
#      |                      |  t-SNE labels   |
#      |  PCA / LLE / MDS /   +-----------------+
#      |  t-SNE (2x2 grid)    |  t-SNE images   |
#      +----------------------+-----------------+
# ---------------------------------------------------------------
fig = plt.figure(figsize=(20, 11), layout="constrained")
fig.suptitle("Chapter 8 - Exercise 10: visualizing MNIST (2,000 images)",
             fontsize=18, fontweight="bold")
# squeeze=False -> always returns a 2D array of subfigures
left, right = fig.subfigures(1, 2, squeeze=False, width_ratios=[1.1, 1],
                             wspace=0.02, **SECTION_STYLE)[0]
top_right, bottom_right = right.subfigures(2, 1, squeeze=False, hspace=0.03,
                                           **SECTION_STYLE)[:, 0]
right.set_frameon(False)

draw_scatter_grid(left)
left.suptitle("1) Four algorithms, colored by digit", **SECTION_TITLE)

draw_labels(top_right.subplots())
top_right.suptitle("2) t-SNE: digits as labels", **SECTION_TITLE)

draw_images(bottom_right.subplots())
bottom_right.suptitle("3) t-SNE: digit images", **SECTION_TITLE)

fig.savefig(OUT / "ex10_all.png", dpi=110, bbox_inches="tight")
print("Done. Figures saved in:", OUT)
plt.show()  # one window with everything; close it to end the program