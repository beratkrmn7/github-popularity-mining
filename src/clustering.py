"""K-means and Ward clustering of repositories by their numeric characteristics.

The rules are in docs/PROPOSAL.md, Amendment 3. Clusters are not compared with the popularity
band, so ``load_rows`` never reads the band, stars, forks or open issues.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from src import config
from src.features import (
    CATEGORICAL_PREDICTORS,
    GROUP,
    LOG_PREDICTORS,
    NUMERIC_PREDICTORS,
    TWO_LEVEL_PREDICTORS,
)
from src.prepare import CLEAN_TABLE
from src.split import TRAIN

COLUMNS = (GROUP, *NUMERIC_PREDICTORS, *CATEGORICAL_PREDICTORS, "is_empty_like", "split")
K_VALUES = tuple(range(2, 11))
N_STARTS = 10
SILHOUETTE_TOLERANCE = 0.01
WARD_ROWS = 5_000
ZERO_FEATURES = ("n_topics", "description_length")
ONLY_ZERO_OR_NOT = 0.90  # share of rows a zero / not zero rule must place correctly


def load_rows() -> pd.DataFrame:
    """Read the training days without any column that measures popularity."""
    table = pd.read_csv(CLEAN_TABLE, keep_default_na=False, usecols=list(COLUMNS))
    return table[table["split"] == TRAIN].drop(columns="split").reset_index(drop=True)


def feature_matrix(rows: pd.DataFrame, with_two_level: bool = False) -> pd.DataFrame:
    """Return the features before scaling. Nothing here learns from the data."""
    values = rows[list(NUMERIC_PREDICTORS)].astype(float)
    values = values.assign(**{name: np.log1p(values[name]) for name in LOG_PREDICTORS})
    if not with_two_level:
        return values
    return values.assign(
        **{
            name: (rows[name] == second).astype(float)
            for name, (_, second) in TWO_LEVEL_PREDICTORS.items()
        }
    )


def kmeans(
    k: int, seed: int = config.RANDOM_STATE, n_starts: int = N_STARTS, scaler: object = None
) -> Pipeline:
    """Scaling and K-means in one object, so that both are always fitted on the same rows."""
    return make_pipeline(
        scaler or StandardScaler(), KMeans(n_clusters=k, n_init=n_starts, random_state=seed)
    )


def labels_by_size(labels: np.ndarray) -> np.ndarray:
    """Number the clusters from 1, the largest first. K-means numbers them arbitrarily."""
    names, counts = np.unique(labels, return_counts=True)
    ranks = np.empty(len(names), dtype=int)
    ranks[np.argsort(-counts, kind="stable")] = np.arange(1, len(names) + 1)
    return ranks[np.searchsorted(names, labels)]


def choose_k(silhouettes: pd.Series) -> int:
    """Return the smallest k whose mean silhouette is within the tolerance of the highest."""
    close = silhouettes[silhouettes >= silhouettes.max() - SILHOUETTE_TOLERANCE]
    return int(close.index.min())


def ari_of_seed(values: pd.DataFrame, reference: np.ndarray, k: int, seed: int) -> float:
    """Agreement between the main result and one run from a single other random start."""
    return adjusted_rand_score(reference, kmeans(k, seed, n_starts=1).fit_predict(values))


def ari_of_resample(
    values: pd.DataFrame, days: pd.Series, reference: np.ndarray, k: int, seed: int
) -> float:
    """Agreement after fitting on days drawn with replacement and labelling all rows."""
    model = kmeans(k).fit(values.iloc[draw_days(days, seed)])
    return adjusted_rand_score(reference, model.predict(values))


def draw_days(days: pd.Series, seed: int) -> np.ndarray:
    """Return the row positions of as many days as there are, drawn with replacement."""
    positions = pd.Series(np.arange(len(days))).groupby(days.to_numpy()).apply(np.asarray)
    drawn = np.random.default_rng(seed).integers(0, len(positions), len(positions))
    return np.concatenate([positions.iloc[day] for day in drawn])


def ward_sample(n_rows: int) -> np.ndarray:
    """Return the sorted positions of the rows used for Ward clustering."""
    rng = np.random.default_rng(config.RANDOM_STATE)
    return np.sort(rng.choice(n_rows, size=min(WARD_ROWS, n_rows), replace=False))


def ward_tree(scaled: np.ndarray) -> np.ndarray:
    """Return the merges of Ward clustering. Each merge adds the least variance within clusters."""
    return linkage(scaled, method="ward")


def cut_tree(tree: np.ndarray, k: int) -> np.ndarray:
    """Cut a tree so that k clusters remain."""
    return fcluster(tree, k, criterion="maxclust")


def zero_groups(rows: pd.DataFrame) -> pd.Series:
    """Name the four groups formed by having topics and having a description."""
    topics = np.where(rows["n_topics"] > 0, "topics", "no topics")
    description = np.where(rows["description_length"] > 0, "description", "no description")
    return pd.Series(topics, index=rows.index) + ", " + description


def zero_rule(rows: pd.DataFrame, labels: np.ndarray) -> dict[str, float | bool]:
    """Check whether the clusters only repeat which rows have no topics or no description."""
    groups = pd.crosstab(zero_groups(rows), labels)
    share = float(groups.max(axis=1).sum() / len(rows))
    return {
        "share_placed_by_zero_rule": share,
        "share_of_largest_cluster": float(groups.sum().max() / len(rows)),
        "ari_with_zero_groups": adjusted_rand_score(zero_groups(rows), labels),
        "only_zero_or_not": share >= ONLY_ZERO_OR_NOT,
    }


def numeric_profile(rows: pd.DataFrame, labels: np.ndarray) -> pd.DataFrame:
    """Medians and quartiles of every cluster on the original scale, and shares of zeros."""
    grouped = rows[list(NUMERIC_PREDICTORS)].groupby(labels)
    quartiles = grouped.quantile([0.25, 0.5, 0.75]).unstack()
    names = {0.25: "q1", 0.5: "median", 0.75: "q3"}
    quartiles.columns = [f"{name}_{names[q]}" for name, q in quartiles.columns]
    zeros = (rows[list(ZERO_FEATURES)] == 0).groupby(labels).mean() * 100
    sizes = grouped.size()
    return pd.concat(
        [
            pd.DataFrame({"repositories": sizes, "percent": sizes / len(rows) * 100}),
            quartiles,
            zeros.add_suffix("_zero_percent"),
        ],
        axis=1,
    ).rename_axis("cluster")


def category_profile(rows: pd.DataFrame, labels: np.ndarray, n_levels: int = 5) -> pd.DataFrame:
    """Share of the most frequent levels of every category in each cluster, in percent."""
    tables = {}
    for name in CATEGORICAL_PREDICTORS:
        common = rows[name].value_counts().index[:n_levels]
        shares = pd.crosstab(labels, rows[name], normalize="index") * 100
        overall = rows[name].value_counts(normalize=True) * 100
        tables[name] = pd.concat(
            [shares.reindex(columns=common).T, overall.reindex(common).rename("all")], axis=1
        )
    return pd.concat(tables, names=["category", "level"])


def leave_one_out(columns: Sequence[str]) -> dict[str, list[str]]:
    """Map every feature to the list of the other features."""
    return {name: [other for other in columns if other != name] for name in columns}
