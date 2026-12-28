"""Check in every training fold which predictors the rule of Amendment 2 would transform.

``size_kb`` and ``description_length`` use log1p because of what they measure. For the other numeric
predictors, Amendment 2 looks at the data: log1p is used if it brings the skewness closer to zero.
That decision was made once, on all 48 training days, and ``src.features`` holds it as a fixed list.
A held-out fold was therefore part of the rows behind the decision for its own training fold.

This check was added in the final review. It repeats the decision inside each training fold and
compares the prepared data with those of the stored pipeline. It changes no model and no result.
Run from the project root:

    python -m src.log_rule
"""

from __future__ import annotations

import warnings
from collections.abc import Iterator
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_is_fitted

from src import config
from src.features import LOG_PREDICTORS, NUMERIC_PREDICTORS, PREDICTORS, build_preprocessor
from src.modelling import (
    BALANCED,
    COMPARISON_SEEDS,
    GROUPED,
    PLAIN,
    SEARCH_SEED,
    load_training_rows,
    make_folds,
)

FIXED_LOG = ("size_kb", "description_length")
RUNS = ((BALANCED, SEARCH_SEED), *((name, seed) for name in (GROUPED, PLAIN) for seed in COMPARISON_SEEDS))  # fmt: skip  # noqa: E501
TABLE = config.TABLES_DIR / "log_rule_by_fold.csv"


def skewness_gain(values: pd.DataFrame) -> pd.Series:
    """Return how much closer to zero log1p brings the skewness. Negative: further away."""
    return values.skew().abs() - np.log1p(values).skew().abs()


class SkewnessLog1p(TransformerMixin, BaseEstimator):
    """Use log1p for the columns in ``always`` and where it brings the skewness closer to zero.

    The decision is learned in ``fit``, so inside a pipeline it only sees the training fold.
    """

    def __init__(self, always: tuple[str, ...] = ()) -> None:
        self.always = always

    def fit(self, values: pd.DataFrame, y: Any = None) -> SkewnessLog1p:
        gain = skewness_gain(values)
        self.feature_names_in_ = np.asarray(values.columns, dtype=object)
        self.logged_ = tuple(name for name in values if name in self.always or gain[name] > 0)
        return self

    def transform(self, values: pd.DataFrame) -> pd.DataFrame:
        check_is_fitted(self)
        return values.assign(**{name: np.log1p(values[name]) for name in self.logged_})

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        check_is_fitted(self)
        return self.feature_names_in_


def build_fold_aware_preprocessor() -> ColumnTransformer:
    """Prepare the predictors like ``src.features``, but learn the use of log1p in ``fit``."""
    categorical = [step for step in build_preprocessor().transformers if "levels" in step[0]]
    numeric = make_pipeline(SkewnessLog1p(FIXED_LOG), StandardScaler())
    return ColumnTransformer(
        [("numeric", numeric, list(NUMERIC_PREDICTORS)), *categorical],
        verbose_feature_names_out=False,
    )


def check_folds(rows: pd.DataFrame) -> pd.DataFrame:
    """Repeat the decision in all folds of the search, the comparison and the plain scheme."""
    return pd.DataFrame(_check_each_fold(rows))


def _check_each_fold(rows: pd.DataFrame) -> Iterator[dict[str, Any]]:
    predictors = rows[list(PREDICTORS)]
    for scheme, seed in RUNS:
        for number, (train, held_out) in enumerate(make_folds(rows, seed, scheme), start=1):
            fitted_on, applied_to = predictors.iloc[train], predictors.iloc[held_out]
            stored = build_preprocessor().fit(fitted_on)
            fold_aware = build_fold_aware_preprocessor().fit(fitted_on)
            logged = fold_aware.named_transformers_["numeric"][0].logged_
            gain = skewness_gain(fitted_on[list(NUMERIC_PREDICTORS)])
            most_common = max(fitted_on[name].value_counts(normalize=True).iloc[0] for name in predictors)  # fmt: skip  # noqa: E501
            yield {
                "validation": scheme,
                "seed": seed,
                "fold": number,
                "log1p": ", ".join(logged),
                "same_decision": set(logged) == set(LOG_PREDICTORS),
                "same_data": _same(stored, fold_aware, fitted_on)
                and _same(stored, fold_aware, applied_to),
                **{f"gain_{name}": gain[name] for name in NUMERIC_PREDICTORS},
                "largest_share_of_one_value": most_common,
            }


def _same(first: ColumnTransformer, second: ColumnTransformer, rows: pd.DataFrame) -> bool:
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Found unknown categories")
        return np.array_equal(first.transform(rows), second.transform(rows))


def main() -> None:
    table = check_folds(load_training_rows())
    table.to_csv(TABLE, index=False, lineterminator="\n")
    print(f"{table['same_decision'].sum()} of {len(table)} folds repeat the stored decision")
    print(f"{table['same_data'].sum()} of {len(table)} folds give the same prepared data")


if __name__ == "__main__":
    main()
