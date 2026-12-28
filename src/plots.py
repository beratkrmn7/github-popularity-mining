"""Figures of the exploratory analysis. Every function returns a figure and saves nothing."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.ticker import EngFormatter
from scipy import stats

from src import config
from src.split import BANDS

INK, SECONDARY_INK, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SERIES = "#257de0"
HIGHLIGHT = "#f47230"
OWNER_COLORS = {"Organization": SERIES, "User": HIGHLIGHT}
BAND_COLORS = dict(zip(BANDS, ("#84b9f3", "#257de0", "#0f4a96"), strict=True))
DIVERGING = LinearSegmentedColormap.from_list("diverging", ["#ec4647", "#efefef", "#257de0"])
N_BINS = 40

STYLE = {
    "figure.dpi": 110,
    "savefig.dpi": 160,
    "savefig.bbox": "tight",
    "font.family": "sans-serif",
    "font.sans-serif": ["Segoe UI", "Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 9,
    "text.color": INK,
    "axes.titlesize": 10,
    "axes.titlelocation": "left",
    "axes.labelcolor": SECONDARY_INK,
    "axes.edgecolor": AXIS,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "xtick.color": SECONDARY_INK,
    "ytick.color": SECONDARY_INK,
    "legend.frameon": False,
}


def use_style() -> None:
    """Apply the shared chart style."""
    plt.rcParams.update(STYLE)


def stars_by_owner(table: pd.DataFrame) -> Figure:
    """Share of repositories with at least x stars, for each owner type, on log scales."""
    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    for owner, color in OWNER_COLORS.items():
        stars = np.sort(table.loc[table["owner_type"] == owner, "stars"])
        share = 1 - np.arange(len(stars)) / len(stars)
        ax.plot(stars, share * 100, color=color, linewidth=2, label=f"{owner} (n = {len(stars):,})")
    for name, threshold in (("medium", config.MEDIUM_MIN_STARS), ("high", config.HIGH_MIN_STARS)):
        ax.axvline(threshold, color=SECONDARY_INK, linewidth=1.5, linestyle=(0, (4, 3)))
        ax.annotate(
            f" {name}: {threshold:,}+", (threshold, 100), color=SECONDARY_INK, va="top", ha="left"
        )
    ax.set(
        xscale="log",
        yscale="log",
        xlabel="Stars (log scale)",
        ylabel="Repositories with at least this many stars (%)",
    )
    ax.xaxis.set_major_formatter("{x:,.0f}")
    ax.yaxis.set_major_formatter("{x:g}")
    ax.legend(loc="upper right")
    return fig


def histograms(table: pd.DataFrame, columns: list[str]) -> Figure:
    """Histograms on the original scale (top) and after log1p (bottom)."""
    fig, axes = plt.subplots(2, len(columns), figsize=(13, 5), layout="constrained")
    for name, (top, bottom) in zip(columns, axes.T, strict=True):
        _histogram(top, table[name], name)
        _histogram(bottom, np.log1p(table[name]), f"log1p({name})")
    for ax in axes[:, 0]:
        ax.set_ylabel("Repositories")
    return fig


def _histogram(ax: Axes, values: pd.Series, label: str) -> None:
    ax.hist(
        values, bins=min(N_BINS, values.nunique()), color=SERIES, edgecolor="white", linewidth=0.5
    )
    ax.set_title(f"skewness {values.skew():.2f}", color=SECONDARY_INK, fontsize=9)
    ax.set_xlabel(label)
    ax.xaxis.set_major_formatter(EngFormatter(sep=""))
    ax.yaxis.set_major_formatter("{x:,.0f}")
    ax.grid(axis="x", visible=False)


def box_plots(values: pd.DataFrame, bands: pd.Series) -> Figure:
    """Box plots of each column by popularity band. Whiskers reach 1.5 IQR."""
    fig, axes = plt.subplots(1, values.shape[1], figsize=(13, 3.6), layout="constrained")
    for name, ax in zip(values, axes, strict=True):
        parts = ax.boxplot(
            [values.loc[bands == band, name] for band in BANDS],
            tick_labels=BANDS,
            widths=0.55,
            patch_artist=True,
            medianprops={"color": INK, "linewidth": 2},
            whiskerprops={"color": SECONDARY_INK},
            capprops={"color": SECONDARY_INK},
            flierprops={"marker": ".", "markersize": 2, "markeredgecolor": AXIS},
        )
        for box, band in zip(parts["boxes"], BANDS, strict=True):
            box.set(facecolor=BAND_COLORS[band], edgecolor="white")
        ax.set_title(name)
        ax.grid(axis="x", visible=False)
    fig.supxlabel("Popularity band", fontsize=9, color=SECONDARY_INK)
    return fig


def qq_plots(values: pd.DataFrame) -> Figure:
    """Normal Q-Q plots. Points on the line would mean a normal distribution."""
    fig, axes = plt.subplots(1, values.shape[1], figsize=(13, 3.2), layout="constrained")
    for name, ax in zip(values, axes, strict=True):
        (theoretical, ordered), (slope, intercept, _) = stats.probplot(values[name])
        ax.plot(theoretical, ordered, ".", color=SERIES, markersize=3, rasterized=True)
        ax.plot(theoretical, intercept + slope * theoretical, color=INK, linewidth=1.5)
        ax.set_title(name)
        ax.set_xlabel("Normal quantiles")
    axes[0].set_ylabel("Observed values")
    return fig


def correlation_heatmap(correlations: pd.DataFrame) -> Figure:
    """Lower triangle of a correlation matrix with the values written in the cells."""
    fig, ax = plt.subplots(figsize=(7, 5.4), layout="constrained")
    shown = correlations.where(np.tri(len(correlations), k=-1, dtype=bool)).iloc[1:, :-1]
    image = ax.imshow(shown, cmap=DIVERGING, vmin=-1, vmax=1)
    for (row, column), value in np.ndenumerate(shown.to_numpy()):
        if np.isfinite(value):
            ax.text(
                column, row, f"{round(value, 2) + 0.0:.2f}", ha="center", va="center", color=INK
            )
    ax.set_xticks(range(shown.shape[1]), shown.columns, rotation=35, ha="right")
    ax.set_yticks(range(shown.shape[0]), shown.index)
    ax.grid(visible=False)
    ax.spines[:].set_visible(False)
    fig.colorbar(image, ax=ax, shrink=0.8, label="Spearman correlation").outline.set_visible(False)
    return fig


def push_scatter(table: pd.DataFrame) -> Figure:
    """Days since the last push against age (left) and against stars (right)."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.4), layout="constrained")
    dots = {"s": 5, "linewidths": 0, "rasterized": True}
    marked = table["pushed_before_created"]
    ordinary, unusual = table[~marked], table[marked]
    left.scatter(
        ordinary["age_days"], ordinary["days_since_push"], color=SERIES, alpha=0.15, **dots
    )
    left.scatter(
        unusual["age_days"],
        unusual["days_since_push"],
        color=HIGHLIGHT,
        s=16,
        linewidths=0,
        label=f"pushed before created ({len(unusual)})",
    )
    last_age = table["age_days"].max()
    left.plot([0, last_age], [0, last_age], color=SECONDARY_INK, linewidth=1, linestyle="--",
              label="push on the day of creation")  # fmt: skip
    left.set(xlabel="age_days", ylabel="days_since_push")
    fig.legend(loc="outside upper left", ncols=2)
    right.scatter(table["days_since_push"], table["stars"], color=SERIES, alpha=0.15, **dots)
    right.set(xlabel="days_since_push", ylabel="Stars (log scale)", yscale="log")
    right.yaxis.set_major_formatter("{x:,.0f}")
    return fig


def band_shares(groups: dict[str, pd.DataFrame]) -> Figure:
    """Share of medium and high repositories in every level of each categorical predictor.

    ``groups`` maps a predictor to the result of ``describe.band_shares``.
    """
    names = list(groups)
    heights = [len(groups[name]) for name in names[1:]]
    fig = plt.figure(figsize=(12, 6), layout="constrained")
    grid = fig.add_gridspec(len(heights), 2, height_ratios=heights)
    axes = [fig.add_subplot(grid[:, 0])]
    axes += [fig.add_subplot(grid[row, 1], sharex=axes[0]) for row in range(len(heights))]
    for name, ax in zip(names, axes, strict=True):
        _band_bars(ax, groups[name], name)
    for ax in (axes[0], axes[-1]):
        ax.set_xlabel("Share of repositories (%)")
    axes[0].legend(loc="lower right")
    return fig


def _band_bars(ax: Axes, shares: pd.DataFrame, name: str) -> None:
    ordered = shares.iloc[::-1]
    left = np.zeros(len(ordered))
    for band in ("medium", "high"):
        ax.barh(
            ordered.index,
            ordered[band],
            left=left,
            height=0.7,
            color=BAND_COLORS[band],
            edgecolor="white",
            linewidth=1,
            label=band,
        )
        left = left + ordered[band].to_numpy()
    ax.set_title(name)
    ax.grid(axis="y", visible=False)
