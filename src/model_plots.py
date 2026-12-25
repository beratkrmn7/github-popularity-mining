"""Figures of the classification analysis. Every function returns a figure and saves nothing."""

from __future__ import annotations

from collections.abc import Mapping

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from sklearn.metrics import precision_recall_curve

from src.plots import AXIS, HIGHLIGHT, INK, SECONDARY_INK, SERIES
from src.split import BANDS

SEQUENTIAL = LinearSegmentedColormap.from_list("sequential", ["#ffffff", "#84b9f3", "#257de0"])
DASHED = (0, (4, 3))


def fold_scores(
    panels: Mapping[str, Mapping[str, pd.DataFrame]], order: list[str], metric: str, label: str
) -> Figure:
    """One panel per comparison: a dot for every fold and a line for the mean of each model.

    ``panels`` maps a title to two named tables of fold scores.
    """
    fig, axes = plt.subplots(
        1, len(panels), figsize=(12, 3.8), sharex=True, sharey=True, layout="constrained"
    )
    for ax, (title, groups) in zip(np.atleast_1d(axes), panels.items(), strict=True):
        for (name, scores), color, shift in zip(
            groups.items(), (SERIES, HIGHLIGHT), (0.17, -0.17), strict=True
        ):
            _fold_dots(ax, scores, order, metric, color, shift, name)
        ax.set(title=title, xlabel=label)
        ax.set_yticks(range(len(order)), [model.replace("_", " ") for model in order[::-1]])
        ax.grid(axis="y", visible=False)
        ax.legend(loc="lower right", fontsize=8)
    return fig


def _fold_dots(
    ax: Axes,
    scores: pd.DataFrame,
    order: list[str],
    metric: str,
    color: str,
    shift: float,
    name: str,
) -> None:
    for position, model in enumerate(order[::-1]):
        values = scores.loc[scores["model"] == model, metric]
        if values.empty:
            continue
        ax.plot(
            values, np.full(len(values), position + shift), "o", color=color, alpha=0.35,
            markersize=5, markeredgewidth=0,
        )  # fmt: skip
        ax.plot([values.mean()] * 2, [position + shift - 0.13, position + shift + 0.13],
                color=color, linewidth=3, solid_capstyle="butt")  # fmt: skip
    ax.plot([], [], "o", color=color, label=f"{name} (dot: fold, line: mean)")


def precision_recall(
    curves: Mapping[str, tuple[np.ndarray, np.ndarray]], prevalence: float
) -> Figure:
    """Precision-recall curves for the high band. ``curves`` maps a name to truth and score."""
    fig, ax = plt.subplots(figsize=(6.2, 4.2), layout="constrained")
    styles = zip((SERIES, HIGHLIGHT, INK), ("-", "-", "-"), strict=True)
    for (name, (is_high, score)), (color, style) in zip(curves.items(), styles, strict=False):
        precision, recall, _ = precision_recall_curve(is_high, score)
        ax.step(recall, precision, where="post", color=color, linestyle=style, linewidth=2,
                label=name)  # fmt: skip
    ax.axhline(prevalence, color=SECONDARY_INK, linewidth=1.5, linestyle=DASHED)
    ax.annotate(
        f"share of high repositories: {prevalence:.1%}", (1, prevalence), xytext=(0, 3),
        textcoords="offset points", ha="right", va="bottom", color=SECONDARY_INK,
    )  # fmt: skip
    ax.set(xlabel="Recall of the high band", ylabel="Precision of the high band")
    ax.set(xlim=(0, 1), ylim=(0, 1.02))
    ax.legend(loc="upper right", fontsize=8)
    return fig


def confusions(tables: Mapping[str, pd.DataFrame]) -> Figure:
    """Confusion matrices. Colour and percentage show the share of each actual band."""
    fig, axes = plt.subplots(
        1, len(tables), figsize=(3.9 * len(tables), 3.5), layout="constrained", squeeze=False
    )
    for ax, (title, counts) in zip(axes[0], tables.items(), strict=True):
        shares = counts.div(counts.sum(axis=1), axis=0) * 100
        ax.imshow(shares, cmap=SEQUENTIAL, vmin=0, vmax=100)
        for (row, column), share in np.ndenumerate(shares.to_numpy()):
            text = f"{share:.0f}%\n({counts.iloc[row, column]:,})"
            ax.text(column, row, text, ha="center", va="center", color=INK, fontsize=9)
        ax.set_xticks(range(len(BANDS)), BANDS)
        ax.set_yticks(range(len(BANDS)), BANDS)
        ax.set(title=title, xlabel="Predicted band", ylabel="Actual band")
        ax.grid(visible=False)
        ax.spines[:].set_visible(False)
    return fig


def importances(drops: pd.DataFrame) -> Figure:
    """Drop in macro F1 for every shuffled predictor: a dot for each fold and the mean."""
    means = drops.groupby("predictor")["drop_in_macro_f1"].mean().sort_values()
    fig, ax = plt.subplots(figsize=(7.5, 4.2), layout="constrained")
    ax.barh(means.index, means, height=0.6, color=SERIES, alpha=0.9)
    for position, name in enumerate(means.index):
        values = drops.loc[drops["predictor"] == name, "drop_in_macro_f1"]
        ax.plot(values, np.full(len(values), position), "o", color=INK, markersize=3, alpha=0.5,
                markeredgewidth=0)  # fmt: skip
    ax.axvline(0, color=AXIS, linewidth=1)
    ax.set_xlabel("Drop in macro F1 when the column is shuffled (bar: mean, dots: 15 folds)")
    ax.grid(axis="y", visible=False)
    return fig


def intervals(scores: pd.DataFrame, reference: pd.Series, names: Mapping[str, str]) -> Figure:
    """Test scores with their intervals, and the cross-validated mean as a second mark."""
    fig, ax = plt.subplots(figsize=(7.5, 0.32 * len(names) + 1.3), layout="constrained")
    positions = np.arange(len(names))[::-1]
    shown = scores.loc[list(names)]
    ax.hlines(positions, shown["low"], shown["high"], color=SERIES, linewidth=2)
    ax.plot(shown["value"], positions, "o", color=SERIES, markersize=8,
            label="12 test days, 95% interval")  # fmt: skip
    ax.plot(reference[list(names)], positions, "D", color=HIGHLIGHT, markersize=6,
            markeredgecolor="white", label="cross-validation on 48 days, mean")  # fmt: skip
    ax.set_yticks(positions, list(names.values()))
    ax.set(xlim=(0, 1), xlabel="Score")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1), ncols=2, fontsize=8)
    return fig
