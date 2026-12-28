"""Repositories whose stars, forks and open issues are unusual for their age.

The rules are in docs/PROPOSAL.md, Amendment 5. A high score means "few repositories lie near this
one". It does not mean that a repository is wrong, bad or manipulated.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler

from src import config
from src.prepare import CLEAN_TABLE

COUNTS = ("stars", "forks", "open_issues")
FEATURES = (*COUNTS, "age_days")
N_TREES = 500
ROWS_PER_TREE = 256
N_NEIGHBORS = 100
SHARE = 0.01  # share of rows that each method flags
# What the exchange of stars does to a row. Every row is in exactly one category.
CHANGED = "selected, stars changed"
IDENTICAL = "selected, stars identical"
NOT_SELECTED = "not selected"
CATEGORIES = (CHANGED, IDENTICAL, NOT_SELECTED)
SIZES = ("below 3", "3 to 10", "above 10")  # factor between old and new stars
EXAMPLES_PER_GROUP = 3
EXAMPLE_COLUMNS = (
    "stars",
    "forks",
    "open_issues",
    "forks_per_star",
    "age_years",
    "days_since_push",
    "owner_type",
    "language",
)


def load_rows() -> pd.DataFrame:
    """Read all sampled days. Nothing is predicted, so no rows have to be held back."""
    table = pd.read_csv(CLEAN_TABLE, keep_default_na=False)
    return table.assign(forks_per_star=table["forks"] / table["stars"])


def feature_matrix(rows: pd.DataFrame) -> pd.DataFrame:
    """Return the four standardised features. The three counts are used as ``log1p``."""
    values = rows[list(FEATURES)].astype(float)
    values = values.assign(**{name: np.log1p(values[name]) for name in COUNTS})
    return pd.DataFrame(StandardScaler().fit_transform(values), values.index, values.columns)


def forest_scores(values: pd.DataFrame, seed: int = config.RANDOM_STATE) -> np.ndarray:
    """Isolation Forest: between 0 and 1, high if few random cuts isolate the row."""
    forest = IsolationForest(n_estimators=N_TREES, max_samples=ROWS_PER_TREE, random_state=seed)
    return -forest.fit(values).score_samples(values)


def lof_scores(values: pd.DataFrame, n_neighbors: int = N_NEIGHBORS) -> np.ndarray:
    """Local Outlier Factor: about 1 if the row lies as densely as its neighbours, else higher."""
    return -LocalOutlierFactor(n_neighbors=n_neighbors).fit(values).negative_outlier_factor_


METHODS: dict[str, Callable[[pd.DataFrame], np.ndarray]] = {
    "isolation_forest": forest_scores,
    "lof": lof_scores,
}


def flag(scores: np.ndarray | pd.Series, share: float = SHARE) -> np.ndarray:
    """Mark the given share of rows with the highest scores, and all rows tied with the last."""
    scores = np.asarray(scores)
    n_flagged = round(share * len(scores))
    return scores >= np.sort(scores)[-n_flagged]


def jaccard(first: np.ndarray, second: np.ndarray) -> float:
    """Shared rows divided by the rows in either set."""
    return float((first & second).sum() / (first | second).sum())


def chance_jaccard(first: np.ndarray, second: np.ndarray) -> float:
    """Jaccard index of two random sets of the same sizes that share as many rows as expected."""
    shared = first.sum() * second.sum() / len(first)
    return float(shared / (first.sum() + second.sum() - shared))


def extreme_in_one_value(rows: pd.DataFrame) -> np.ndarray:
    """Mark rows whose stars, forks or open issues lie in the top 1% of that column."""
    return np.any([flag(rows[name]) for name in COUNTS], axis=0)


# --- Artificial anomalies --------------------------------------------------------------------


def exchange_stars(
    rows: pd.DataFrame, seed: int, share: float = SHARE
) -> tuple[pd.DataFrame, np.ndarray]:
    """Give random rows the stars of other random rows. Return the table and the drawn rows.

    The other row can have the same number of stars. Such a row is drawn, but nothing changes.
    """
    rng = np.random.default_rng(seed)
    n_rows = len(rows)
    drawn = rng.choice(n_rows, round(share * n_rows), replace=False)
    donors = rng.integers(0, n_rows - 1, len(drawn))
    donors = donors + (donors >= drawn)  # skips the row itself
    stars = rows["stars"].to_numpy()
    changed = stars.copy()
    changed[drawn] = stars[donors]
    return rows.assign(stars=changed), drawn


def category_of(before: pd.Series, after: pd.Series, selected: np.ndarray) -> np.ndarray:
    """Name for every row of the table what the exchange did to it."""
    is_selected = np.zeros(len(before), dtype=bool)
    is_selected[selected] = True
    has_changed = np.asarray(before) != np.asarray(after)
    if (has_changed & ~is_selected).any():
        raise ValueError("The stars of a row changed, although it was not selected.")
    return np.select([has_changed, is_selected], [CHANGED, IDENTICAL], NOT_SELECTED)


def size_of_change(before: pd.Series, after: pd.Series) -> np.ndarray:
    """Name the factor between the old and the new number of stars."""
    before, after = np.asarray(before), np.asarray(after)
    factor = np.maximum(before, after) / np.minimum(before, after)
    return np.select([factor < 3, factor <= 10], SIZES[:2], SIZES[2])


def direction_of_change(before: pd.Series, after: pd.Series) -> np.ndarray:
    """Name the direction of the change."""
    before, after = np.asarray(before), np.asarray(after)
    return np.select([after > before, after < before], ["more stars", "fewer stars"], "same")


# --- Review of the flagged rows --------------------------------------------------------------


def group_of(forest: np.ndarray, lof: np.ndarray) -> np.ndarray:
    """Name by which method a row is flagged."""
    names = ["both methods", "only Isolation Forest", "only LOF"]
    return np.select([forest & lof, forest, lof], names, "not flagged")


def describe_group(rows: pd.DataFrame) -> dict[str, float]:
    """Medians and shares that describe a set of rows."""
    medians = ("stars", "forks", "open_issues", "age_days", "days_since_push")
    ratio = rows["forks_per_star"].quantile([0.25, 0.5, 0.75])
    return {
        "repositories": len(rows),
        **{f"median_{name}": rows[name].median() for name in medians},
        "forks_per_star_q1": ratio[0.25],
        "forks_per_star_median": ratio[0.5],
        "forks_per_star_q3": ratio[0.75],
        "low_percent": (rows["popularity_band"] == "low").mean() * 100,
        "medium_percent": (rows["popularity_band"] == "medium").mean() * 100,
        "high_percent": (rows["popularity_band"] == "high").mean() * 100,
        "organization_percent": (rows["owner_type"] == "Organization").mean() * 100,
        "extreme_in_one_value_percent": rows["extreme_in_one_value"].mean() * 100,
        "empty_like": int(rows["is_empty_like"].sum()),
    }


def patterns(rows: pd.DataFrame) -> pd.DataFrame:
    """Mark three simple patterns. They were chosen after the first look at the flagged rows."""
    return pd.DataFrame(
        {
            "more forks than stars": rows["forks"] > rows["stars"],
            "no forks": rows["forks"] == 0,
            "more open issues than stars": rows["open_issues"] > rows["stars"],
        }
    )


def examples(rows: pd.DataFrame, scores: np.ndarray) -> pd.DataFrame:
    """Return the highest scores, and the highest among rows that are not extreme in one value."""
    ranked = rows.assign(age_years=rows["age_days"] / 365.25).iloc[np.argsort(-scores)]
    chosen = {
        "highest score": ranked.head(EXAMPLES_PER_GROUP),
        "highest score without an extreme value": ranked[~ranked["extreme_in_one_value"]].head(
            EXAMPLES_PER_GROUP
        ),
    }
    table = pd.concat(chosen, names=["chosen_as", "row"]).reset_index("row", drop=True)
    shown = table[list(EXAMPLE_COLUMNS)]
    numbers = shown.select_dtypes("number").columns
    return shown.assign(**{name: round_to_two_digits(shown[name]) for name in numbers})


def round_to_two_digits(values: pd.Series) -> pd.Series:
    """Round to two significant digits. This does not make a row anonymous (docs/ETHICS.md)."""
    return values.map(lambda value: float(f"{value:.2g}"))
