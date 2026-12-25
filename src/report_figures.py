"""Draw the figures of the report at their printed size, so that their text stays readable.

The same plot functions as in the notebooks are used, with the stored results. Only sizes and a few
labels differ. ``draw_all`` is called by ``src.build_report``.
"""

from __future__ import annotations

from collections.abc import Callable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_samples

from src import (
    anomaly,
    anomaly_plots,
    cluster_plots,
    clustering,
    config,
    describe,
    model_plots,
    plots,
)
from src.compare import HELD_OUT
from src.evaluation import confusion_table, join_rows
from src.features import CATEGORICAL_PREDICTORS, NUMERIC_PREDICTORS
from src.final_test import TEST_PREDICTIONS
from src.modelling import GROUPED, PLAIN
from src.prepare import CLEAN_TABLE
from src.run_anomaly import SCORES
from src.scoring import HIGH
from src.split import TRAIN

FOLDER = config.PROJECT_ROOT / "report" / "figures"
DPI = 300
FULL_WIDTH = 6.3  # inches between the margins of the page
RARE_LEVEL = 0.01
MODEL_ORDER = [
    "most_frequent",
    "stratified",
    "logistic_regression",
    "random_forest",
    "gradient_boosting",
]
SHORT_NAMES = {
    "age_days": "Age (days)",
    "days_since_push": "Last push (days)",
    "size_kb": "Size (log)",
    "n_topics": "Topics (log)",
    "description_length": "Description (log)",
}
CURVE_NAMES = (
    ("K-means, all rows", "Ward, 5,000 rows"),
    ("days resampled", "other random starts"),
)
TEST_NAMES = {
    "macro_f1": "Macro F1",
    "accuracy": "Accuracy",
    "weighted_f1": "Weighted F1",
    "f1_low": "F1 low",
    "f1_medium": "F1 medium",
    "f1_high": "F1 high",
    "precision_high": "Precision high",
    "recall_high": "Recall high",
    "ap_high": "Average precision high",
}


def draw_all() -> list[str]:
    """Draw every figure and return the file names."""
    plots.use_style()
    FOLDER.mkdir(parents=True, exist_ok=True)
    table = pd.read_csv(CLEAN_TABLE, keep_default_na=False)
    makers: tuple[Callable[[pd.DataFrame], dict[str, tuple[Figure, tuple[float, float]]]], ...]
    makers = (_exploration, _clusters, _models, _anomalies)
    names = []
    for make in makers:
        for name, (figure, size) in make(table).items():
            figure.set_size_inches(*size)
            figure.savefig(FOLDER / f"{name}.png", dpi=DPI)
            plt.close(figure)
            names.append(f"{name}.png")
    return names


def _exploration(table: pd.DataFrame) -> dict[str, tuple[Figure, tuple[float, float]]]:
    train = table[table["split"] == TRAIN]
    values = clustering.feature_matrix(train).rename(columns=SHORT_NAMES)
    shares = {
        name: describe.band_shares(train[name], train["popularity_band"], RARE_LEVEL)
        for name in ("language", *(n for n in CATEGORICAL_PREDICTORS if n != "language"))
    }
    correlations = pd.read_csv(config.TABLES_DIR / "spearman_training_days.csv", index_col=0)
    with plt.rc_context({"font.size": 8, "axes.titlesize": 8}):
        boxes = plots.box_plots(values, train["popularity_band"])
        for ax in boxes.axes:
            ax.tick_params(axis="x", labelsize=7)
        normal = plots.qq_plots(values)
        for ax in normal.axes:
            ax.set_xlabel("")
        normal.supxlabel("Normal quantiles", fontsize=8, color=plots.SECONDARY_INK)
        levels = plots.band_shares(shares)
    owners = plots.stars_by_owner(table)
    owners.axes[0].legend(loc="lower center", bbox_to_anchor=(0.45, 1.0), ncols=2)
    return {
        "histograms": (
            plots.histograms(train, ["stars", "size_kb", "days_since_push"]),
            (FULL_WIDTH, 3.3),
        ),
        "box_plots": (boxes, (FULL_WIDTH, 2.2)),
        "qq_plots": (normal, (FULL_WIDTH, 1.9)),
        "band_shares": (levels, (FULL_WIDTH, 5.4)),
        "correlations": (plots.correlation_heatmap(correlations), (4.9, 3.6)),
        "push_scatter": (plots.push_scatter(train), (FULL_WIDTH, 2.7)),
        "stars_by_owner": (owners, (4.6, 2.7)),
    }


def _clusters(table: pd.DataFrame) -> dict[str, tuple[Figure, tuple[float, float]]]:
    del table  # the clustering reads its own columns, without any measure of popularity
    rows = clustering.load_rows()
    values = clustering.feature_matrix(rows)
    scores = pd.read_csv(config.TABLES_DIR / "clustering_k.csv", index_col="k")
    k = clustering.choose_k(scores["silhouette"])
    model = clustering.kmeans(k).fit(values)
    scaled, labels = model[0].transform(values), clustering.labels_by_size(model[-1].labels_)
    sample = clustering.ward_sample(len(rows))
    pca = PCA(2).fit(scaled)
    means = pd.DataFrame(scaled, columns=[SHORT_NAMES[n] for n in values]).groupby(labels).mean()
    with plt.rc_context({"font.size": 8, "axes.titlesize": 8}):
        curves = cluster_plots.k_curves(scores, k)
        for ax, names in zip(curves.axes[1:], CURVE_NAMES, strict=True):
            lines = [line for line in ax.get_lines() if not line.get_label().startswith("_")]
            ax.legend(lines, names, loc="upper center", bbox_to_anchor=(0.5, -0.28), fontsize=7)
        parts = cluster_plots.components(
            pca.transform(scaled), labels, pca.explained_variance_ratio_
        )
        parts.supxlabel(parts.get_supxlabel(), fontsize=8)
        parts.supylabel(parts.get_supylabel().replace(" of the variance", ""), fontsize=8)
        tree = cluster_plots.tree(clustering.ward_tree(scaled[sample]), k)
        centres = cluster_plots.centres(means)
    of_sample = silhouette_samples(scaled[sample], labels[sample])
    return {
        "cluster_k_curves": (curves, (FULL_WIDTH, 2.7)),
        "cluster_dendrogram": (tree, (FULL_WIDTH, 2.4)),
        "cluster_pca": (parts, (FULL_WIDTH, 2.0)),
        "cluster_centres": (centres, (FULL_WIDTH, 2.1)),
        "cluster_silhouettes": (
            cluster_plots.silhouettes(of_sample, labels[sample]),
            (4.4, 2.6),
        ),
    }


def _models(table: pd.DataFrame) -> dict[str, tuple[Figure, tuple[float, float]]]:
    folds = pd.read_csv(config.TABLES_DIR / "cv_fold_scores.csv")
    everything = folds[folds["predictors"] == "all"]
    grouped = everything[everything["validation"] == GROUPED]
    panels = {
        "Validation scheme": {
            "days together": grouped,
            "single repositories": everything[everything["validation"] == PLAIN],
        },
        "Predictors": {
            "all": grouped,
            "without last push": folds[folds["predictors"] != "all"],
        },
    }
    test = join_rows(pd.read_csv(TEST_PREDICTIONS), table)
    held_out = join_rows(pd.read_csv(HELD_OUT), table)
    repetitions = held_out["seed"].nunique()
    is_high = (test["popularity_band"] == HIGH).to_numpy()
    curve = {"random forest, test days": (is_high, test["p_high"])}
    drops = pd.read_csv(config.TABLES_DIR / "permutation_importance.csv")
    importances = model_plots.importances(drops)
    importances.axes[0].set_xlabel("Drop in macro F1 (bar: mean, dots: 15 folds)")
    with plt.rc_context({"font.size": 8, "axes.titlesize": 9}):
        dots = model_plots.fold_scores(panels, MODEL_ORDER, "macro_f1", "Macro F1 on the fold")
        for ax in dots.axes:
            for text in ax.get_legend().get_texts():
                text.set_text(text.get_text().removesuffix(" (dot: fold, line: mean)"))
    confusions = {
        "Cross-validation, 48 days": (confusion_table(held_out) / repetitions).round().astype(int),
        "Test, 12 days": confusion_table(test),
    }
    scores = pd.read_csv(config.TABLES_DIR / "test_scores.csv", index_col=0)
    main = grouped[grouped["model"] == "random_forest"].mean(numeric_only=True)
    with plt.rc_context({"font.size": 7, "axes.titlesize": 8, "axes.labelsize": 7}):
        matrices = model_plots.confusions(confusions)
        for text in [text for ax in matrices.axes for text in ax.texts]:
            text.set_fontsize(7)
        matrices.axes[1].set_ylabel("")
        curves = model_plots.precision_recall(curve, is_high.mean())
        lines = curves.axes[0].get_lines()
        curves.axes[0].legend(lines, ["random forest", "guessing"], loc="upper right", fontsize=7)
    result = model_plots.intervals(scores, main, TEST_NAMES)
    result.axes[0].legend(loc="lower center", bbox_to_anchor=(0.4, 1.02), ncols=2, markerscale=0.8)
    return {
        "cv_macro_f1": (dots, (FULL_WIDTH, 2.6)),
        "test_confusion": (matrices, (3.9, 2.1)),
        "test_precision_recall": (curves, (2.4, 2.1)),
        "permutation_importance": (importances, (4.9, 2.7)),
        "test_scores": (result, (5.2, 3.1)),
    }


def _anomalies(table: pd.DataFrame) -> dict[str, tuple[Figure, tuple[float, float]]]:
    scores = pd.read_csv(SCORES, index_col="row")
    flags: dict[str, np.ndarray] = {name: anomaly.flag(scores[name]) for name in scores}
    by_change = pd.read_csv(config.TABLES_DIR / "anomaly_check_by_change.csv")
    with plt.rc_context({"font.size": 8}):
        points = anomaly_plots.flagged_points(table, flags)
    return {
        "anomaly_flagged": (points, (FULL_WIDTH, 4.3)),
        "anomaly_scores": (anomaly_plots.score_map(scores, flags), (4.6, 3.1)),
        "anomaly_check": (
            anomaly_plots.found_by_change(by_change, 100 * anomaly.SHARE),
            (FULL_WIDTH, 2.5),
        ),
    }


assert set(SHORT_NAMES) == set(NUMERIC_PREDICTORS)
