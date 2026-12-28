"""Smoke tests: every figure can be drawn from a small table."""

from __future__ import annotations

import matplotlib
import numpy as np
import pandas as pd
import pytest

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from src import plots
from src.describe import band_shares

pytestmark = pytest.mark.unit

N_ROWS = 60


@pytest.fixture
def table() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    return pd.DataFrame(
        {
            "age_days": rng.integers(400, 2_900, N_ROWS),
            "days_since_push": rng.integers(0, 400, N_ROWS),
            "stars": rng.integers(10, 5_000, N_ROWS),
            "owner_type": ["User", "Organization"] * (N_ROWS // 2),
            "popularity_band": ["low", "medium", "high"] * (N_ROWS // 3),
            "pushed_before_created": [True] + [False] * (N_ROWS - 1),
        }
    )


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def test_stars_by_owner_starts_at_all_repositories(table):
    ax = plots.stars_by_owner(table).axes[0]

    assert [line.get_ydata()[0] for line in ax.lines[:2]] == [100, 100]


def test_heatmap_writes_each_pair_once(table):
    correlations = table[["age_days", "days_since_push", "stars"]].corr("spearman")

    ax = plots.correlation_heatmap(correlations).axes[0]

    assert len(ax.texts) == 3


def test_columns_get_one_panel_each(table):
    values = table[["age_days", "days_since_push"]]

    assert len(plots.histograms(table, list(values)).axes) == 4
    assert len(plots.box_plots(values, table["popularity_band"]).axes) == 2
    assert len(plots.qq_plots(values).axes) == 2


def test_scatter_names_the_number_of_marked_rows(table):
    legend = plots.push_scatter(table).legends[0]

    assert legend.get_texts()[0].get_text() == "pushed before created (1)"


def test_scatter_draws_the_day_of_creation_as_a_diagonal(table):
    (diagonal,) = plots.push_scatter(table).axes[0].get_lines()

    assert list(diagonal.get_xdata()) == list(diagonal.get_ydata()) == [0, table["age_days"].max()]


def test_every_category_gets_a_panel(table):
    shares = band_shares(table["owner_type"], table["popularity_band"])

    assert len(plots.band_shares({"a": shares, "b": shares, "c": shares}).axes) == 3
