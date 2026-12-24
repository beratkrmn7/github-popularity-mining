"""Train/test split of docs/PROPOSAL.md, Amendment 2: whole days, balanced by band."""

from __future__ import annotations

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from src import config

TRAIN, TEST = "train", "test"
N_FOLDS = 5  # the first of five folds is the test set, so it holds about 20%
BANDS = ("low", "medium", "high")


def add_split(table: pd.DataFrame) -> pd.DataFrame:
    """Add the column ``split``. All repositories of one day are on the same side."""
    test_days = _draw_test_days(table["created_day"], table["popularity_band"])
    is_test = table["created_day"].isin(test_days)
    return table.assign(split=is_test.map({True: TEST, False: TRAIN}))


def days_by_split(table: pd.DataFrame) -> pd.DataFrame:
    """List every day with its side and its number of repositories in each band."""
    counts = pd.crosstab(table["created_day"], table["popularity_band"])
    counts = counts.reindex(columns=list(BANDS), fill_value=0)
    sides = table.groupby("created_day")["split"].first()
    days = pd.DataFrame({"split": sides, "repositories": counts.sum(axis=1)}).join(counts)
    return days.reset_index()


def _draw_test_days(days: pd.Series, bands: pd.Series) -> frozenset[str]:
    folds = StratifiedGroupKFold(N_FOLDS, shuffle=True, random_state=config.RANDOM_STATE)
    _, test_rows = next(folds.split(days, bands, groups=days))
    return frozenset(days.iloc[test_rows])
