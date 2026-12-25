"""Figures of the clustering analysis. Every function returns a figure and saves nothing."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from scipy.cluster.hierarchy import dendrogram

from src.plots import AXIS, DIVERGING, HIGHLIGHT, INK, SECONDARY_INK, SERIES

DASHED = (0, (4, 3))
N_LEAVES = 30


def k_curves(scores: pd.DataFrame, chosen: int) -> Figure:
    """Elbow curve, mean silhouettes and stability for every number of clusters."""
    fig, (elbow, silhouette, stability) = plt.subplots(
        1, 3, figsize=(13, 3.8), layout="constrained"
    )
    _line(elbow, scores["inertia"], SERIES, "K-means")
    elbow.set(title="Elbow curve", ylabel="Inertia (sum of squared distances)")
    elbow.set_ylim(bottom=0)
    elbow.yaxis.set_major_formatter("{x:,.0f}")
    _line(silhouette, scores["silhouette"], SERIES, "K-means, all training rows")
    _line(silhouette, scores["ward_silhouette"], HIGHLIGHT, "Ward, 5,000 rows")
    silhouette.set(title="Mean silhouette", ylabel="Mean silhouette")
    _line(
        stability,
        scores["bootstrap_ari_median"],
        SERIES,
        "days resampled (median, line down to the 5% quantile)",
    )
    stability.vlines(
        scores.index,
        scores["bootstrap_ari_p05"],
        scores["bootstrap_ari_median"],
        color=SERIES,
        linewidth=2,
        alpha=0.4,
    )
    _line(stability, scores["seed_ari_median"], HIGHLIGHT, "other random starts (median)")
    stability.set(title="Agreement with the main result", ylabel="Adjusted Rand index")
    stability.set_ylim(0, 1.03)
    for ax in (elbow, silhouette, stability):
        ax.axvline(chosen, color=SECONDARY_INK, linewidth=1.2, linestyle=DASHED, zorder=0)
        ax.set_xlabel("Number of clusters k (dashed: chosen)")
        ax.set_xticks(scores.index)
        ax.grid(axis="x", visible=False)
    for ax in (silhouette, stability):
        ax.legend(loc="best", fontsize=8, frameon=True, edgecolor="none", framealpha=1)
    return fig


def _line(ax: Axes, values: pd.Series, color: str, label: str) -> None:
    ax.plot(values.index, values, color=color, linewidth=2, marker="o", markersize=5, label=label)


def silhouettes(values: np.ndarray, labels: np.ndarray) -> Figure:
    """Sorted silhouettes of the rows of each cluster."""
    fig, ax = plt.subplots(figsize=(7, 4.2), layout="constrained")
    start, gap = 0, max(1, len(values) // 60)
    for cluster in np.unique(labels):
        ordered = np.sort(values[labels == cluster])
        ax.fill_betweenx(
            np.arange(start, start + len(ordered)), 0, ordered, color=SERIES, linewidth=0
        )
        ax.annotate(
            f"cluster {cluster}",
            (0, start + len(ordered) / 2),
            xycoords=("axes fraction", "data"),
            xytext=(-6, 0),
            textcoords="offset points",
            ha="right",
            va="center",
        )
        start += len(ordered) + gap
    ax.axvline(values.mean(), color=INK, linewidth=1.5, linestyle=DASHED)
    ax.annotate(
        f" mean {values.mean():.2f}", (values.mean(), 1), xycoords=("data", "axes fraction"),
        va="top",
    )  # fmt: skip
    ax.set_xlabel("Silhouette")
    ax.set_yticks([])
    ax.grid(axis="y", visible=False)
    return fig


def tree(merges: np.ndarray, k: int) -> Figure:
    """The last merges of Ward clustering with the cut that leaves k clusters."""
    fig, ax = plt.subplots(figsize=(11, 4.2), layout="constrained")
    dendrogram(
        merges,
        p=N_LEAVES,
        truncate_mode="lastp",
        color_threshold=0,
        above_threshold_color=SERIES,
        leaf_rotation=90,
        leaf_font_size=8,
        ax=ax,
    )
    cut = (merges[-k, 2] + merges[-k + 1, 2]) / 2
    ax.axhline(cut, color=INK, linewidth=1.5, linestyle=DASHED)
    ax.annotate(
        f"cut into {k} clusters", (1, cut), xycoords=("axes fraction", "data"),
        xytext=(0, 3), textcoords="offset points", ha="right", va="bottom",
    )  # fmt: skip
    ax.set(xlabel="Number of repositories in each branch", ylabel="Ward distance of the merge")
    ax.grid(axis="x", visible=False)
    return fig


def components(points: np.ndarray, labels: np.ndarray, explained: np.ndarray) -> Figure:
    """Two principal components with one panel per cluster and all other rows in grey."""
    clusters = np.unique(labels)
    n_columns = min(4, len(clusters))
    n_rows = int(np.ceil(len(clusters) / n_columns))
    fig, axes = plt.subplots(
        n_rows, n_columns, figsize=(3.2 * n_columns, 3.1 * n_rows), sharex=True, sharey=True,
        layout="constrained", squeeze=False,
    )  # fmt: skip
    dots = {"s": 3, "linewidths": 0, "rasterized": True}
    for ax, cluster in zip(axes.flat, clusters, strict=False):
        inside = labels == cluster
        ax.scatter(*points[~inside].T, color=AXIS, alpha=0.25, **dots)
        ax.scatter(*points[inside].T, color=SERIES, alpha=0.35, **dots)
        ax.set_title(f"Cluster {cluster} ({inside.sum():,})")
    for ax in axes.flat[len(clusters) :]:
        ax.set_visible(False)
    fig.supxlabel(f"First component ({explained[0]:.0%} of the variance)", fontsize=9)
    fig.supylabel(f"Second component ({explained[1]:.0%} of the variance)", fontsize=9)
    return fig


def centres(means: pd.DataFrame) -> Figure:
    """Cluster means in standard deviations from the overall mean."""
    fig, ax = plt.subplots(figsize=(7.5, 0.5 * len(means) + 1.4), layout="constrained")
    limit = float(np.abs(means.to_numpy()).max())
    image = ax.imshow(means, cmap=DIVERGING, vmin=-limit, vmax=limit, aspect="auto")
    for (row, column), value in np.ndenumerate(means.to_numpy()):
        ax.text(column, row, f"{round(value, 1) + 0.0:+.1f}", ha="center", va="center", color=INK)
    ax.set_xticks(range(means.shape[1]), means.columns)
    ax.set_yticks(range(len(means)), [f"cluster {name}" for name in means.index])
    ax.grid(visible=False)
    ax.spines[:].set_visible(False)
    bar = fig.colorbar(image, ax=ax, shrink=0.9, label="Standard deviations from the mean")
    bar.outline.set_visible(False)
    return fig
