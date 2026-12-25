"""Figures of the anomaly detection. Every function returns a figure and saves nothing."""

from __future__ import annotations

from collections.abc import Mapping

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from src.anomaly import SIZES
from src.plots import AXIS, HIGHLIGHT, INK, SECONDARY_INK, SERIES

DASHED = (0, (4, 3))
NAMES = {"isolation_forest": "Isolation Forest", "lof": "LOF"}
COLORS = {"isolation_forest": SERIES, "lof": HIGHLIGHT}
TICKS = np.array([0, 1, 10, 100, 1_000, 10_000, 100_000])


def flagged_points(rows: pd.DataFrame, flags: Mapping[str, np.ndarray]) -> Figure:
    """Forks and open issues against stars. One column per method, flagged rows in colour."""
    fig, axes = plt.subplots(
        2, len(flags), figsize=(7.5, 6), sharex=True, sharey="row", layout="constrained"
    )
    for (method, mask), column in zip(flags.items(), axes.T, strict=True):
        for ax, name in zip(column, ("forks", "open_issues"), strict=True):
            points = np.log1p(rows[["stars", name]].to_numpy())
            ax.scatter(*points[~mask].T, s=3, color=AXIS, linewidths=0, alpha=0.4, rasterized=True)
            ax.scatter(*points[mask].T, s=7, color=COLORS[method], linewidths=0, rasterized=True)
            _count_axis(ax.yaxis, points[:, 1].max())
        _count_axis(column[1].xaxis, np.log1p(rows["stars"].max()))
        column[0].set_title(f"{NAMES[method]}: {mask.sum():,} flagged")
        column[1].set_xlabel("Stars (log scale)")
    axes[0, 0].set_ylabel("Forks (log scale)")
    axes[1, 0].set_ylabel("Open issues (log scale)")
    axes[0, 0].set_xlim(np.log1p(8), np.log1p(rows["stars"].max()) + 0.3)
    return fig


def _count_axis(axis: object, highest: float) -> None:
    shown = TICKS[np.log1p(TICKS) <= highest + 0.3]
    axis.set_ticks(np.log1p(shown), [f"{tick:,}" for tick in shown])


def score_map(scores: pd.DataFrame, flags: Mapping[str, np.ndarray]) -> Figure:
    """Scores of both methods against each other, with the limits of the top 1%."""
    fig, ax = plt.subplots(figsize=(6, 4.4), layout="constrained")
    forest, lof = flags["isolation_forest"], flags["lof"]
    groups = (
        (~forest & ~lof, AXIS, "not flagged"),
        (forest & ~lof, SERIES, "only Isolation Forest"),
        (lof & ~forest, HIGHLIGHT, "only LOF"),
        (forest & lof, INK, "both"),
    )
    for mask, color, name in groups:
        ax.scatter(
            scores.loc[mask, "isolation_forest"], scores.loc[mask, "lof"], s=6, color=color,
            linewidths=0, rasterized=True, label=f"{name} ({mask.sum():,})",
        )  # fmt: skip
    ax.axvline(scores.loc[forest, "isolation_forest"].min(), color=SECONDARY_INK, linewidth=1.2,
               linestyle=DASHED)  # fmt: skip
    ax.axhline(scores.loc[lof, "lof"].min(), color=SECONDARY_INK, linewidth=1.2, linestyle=DASHED)
    ax.set(xlabel="Isolation Forest score", ylabel="LOF score")
    ax.legend(loc="upper left", fontsize=8, markerscale=2)
    return fig


def found_by_change(checked: pd.DataFrame, chance_percent: float) -> Figure:
    """Share of rows with exchanged stars that is flagged, by size and direction of the change."""
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.4), sharey=True, layout="constrained")
    for ax, direction in zip(axes, ("more stars", "fewer stars"), strict=True):
        shown = checked[checked["direction"] == direction].set_index("size")
        for method, shift in zip(NAMES, (-0.2, 0.2), strict=True):
            heights = shown.loc[shown["method"] == method, "flagged_percent"].loc[list(SIZES)]
            _labelled_bars(ax, np.arange(len(SIZES)) + shift, heights, method)
        ax.axhline(chance_percent, color=INK, linewidth=1.2, linestyle=DASHED, label="chance (1%)")
        ax.set_xticks(range(len(SIZES)), SIZES)
        ax.set(title=f"{direction.capitalize()} than before", xlabel="Factor of the change")
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Changed rows that are flagged (%)")
    axes[0].set_ylim(0, 100)
    axes[1].legend(loc="upper left", fontsize=8)
    return fig


def _labelled_bars(ax: Axes, positions: np.ndarray, heights: pd.Series, method: str) -> None:
    ax.bar(positions, heights, width=0.36, color=COLORS[method], label=NAMES[method])
    for position, height in zip(positions, heights, strict=True):
        ax.annotate(f"{height:.0f}" if height >= 1 else f"{height:.1f}", (position, height),
                    xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8)  # fmt: skip
