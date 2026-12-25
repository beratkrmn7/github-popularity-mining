"""Smoke tests: the figures of the clustering, classification and anomaly analyses can be drawn."""

from __future__ import annotations

import matplotlib
import numpy as np
import pandas as pd
import pytest

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from src import anomaly, anomaly_plots, cluster_plots, clustering, model_plots
from src.split import BANDS

pytestmark = pytest.mark.unit

RNG = np.random.default_rng(0)
POINTS = RNG.normal(size=(90, 2))
LABELS = np.repeat([1, 2, 3], 30)


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def test_k_curves_have_three_panels():
    columns = [
        "inertia",
        "silhouette",
        "ward_silhouette",
        "bootstrap_ari_median",
        "bootstrap_ari_p05",
        "seed_ari_median",
    ]
    scores = pd.DataFrame(RNG.random((9, 6)), index=range(2, 11), columns=columns)

    assert len(cluster_plots.k_curves(scores, chosen=4).axes) == 3


def test_every_cluster_gets_a_panel_and_a_silhouette():
    panels = cluster_plots.components(POINTS, LABELS, np.array([0.5, 0.2])).axes
    silhouettes = cluster_plots.silhouettes(RNG.random(90), LABELS).axes[0]

    assert [ax.get_title() for ax in panels] == [f"Cluster {k} (30)" for k in (1, 2, 3)]
    assert len(silhouettes.collections) == 3


def test_cut_of_the_tree_leaves_k_clusters():
    merges = clustering.ward_tree(POINTS)
    ax = cluster_plots.tree(merges, k=3).axes[0]
    cut = ax.lines[-1].get_ydata()[0]

    assert (merges[:, 2] > cut).sum() == 2


def test_centres_write_every_value():
    means = pd.DataFrame(RNG.normal(size=(3, 5)), index=[1, 2, 3], columns=list("abcde"))

    assert len(cluster_plots.centres(means).axes[0].texts) == 15


def test_model_figures_can_be_drawn():
    folds = pd.DataFrame({"model": ["a", "b"] * 15, "macro_f1": RNG.random(30)})
    counts = pd.DataFrame(RNG.integers(1, 50, (3, 3)), index=BANDS, columns=BANDS)
    drops = pd.DataFrame({"predictor": ["x", "y"] * 15, "drop_in_macro_f1": RNG.random(30)})
    is_high = np.arange(50) % 5 == 0
    scores = pd.DataFrame({"value": 0.5, "low": 0.4, "high": 0.6}, index=["macro_f1", "accuracy"])
    panels = {"p": {"one": folds, "two": folds}, "q": {"one": folds, "two": folds.head(0)}}

    assert len(model_plots.fold_scores(panels, ["a", "b"], "macro_f1", "Macro F1").axes) == 2
    assert len(model_plots.confusions({"cv": counts, "test": counts}).axes) == 2
    assert model_plots.importances(drops).axes[0].get_yticklabels()[0].get_text() in ("x", "y")
    assert model_plots.precision_recall({"test": (is_high, RNG.random(50))}, 0.2).axes
    assert model_plots.intervals(
        scores, scores["value"], {"macro_f1": "Macro F1", "accuracy": "Accuracy"}
    ).axes


def test_anomaly_figures_show_every_group():
    rows = pd.DataFrame(RNG.integers(10, 5000, (90, 3)), columns=["stars", "forks", "open_issues"])
    scores = pd.DataFrame(RNG.random((90, 2)), columns=list(anomaly.METHODS))
    flags = {name: anomaly.flag(scores[name], 0.2) for name in scores}

    points = anomaly_plots.flagged_points(rows, flags)
    score_map = anomaly_plots.score_map(scores, flags)

    assert [ax.get_title() for ax in points.axes[:2]] == [
        "Isolation Forest: 18 flagged",
        "LOF: 18 flagged",
    ]
    assert len(score_map.axes[0].get_legend().get_texts()) == 4


def test_check_figure_has_a_bar_for_every_method_and_size():
    keys = [(m, s, d) for m in anomaly.METHODS for s in anomaly.SIZES
            for d in ("more stars", "fewer stars")]  # fmt: skip
    checked = pd.DataFrame(keys, columns=["method", "size", "direction"]).assign(flagged_percent=5)

    figure = anomaly_plots.found_by_change(checked, 1.0)

    assert [len(ax.patches) for ax in figure.axes] == [6, 6]
