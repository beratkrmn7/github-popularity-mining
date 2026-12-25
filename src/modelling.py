"""Models, search grid and folds of docs/PROPOSAL.md, Amendments 3 and 4."""

from __future__ import annotations

from collections.abc import Collection, Mapping
from typing import Any, NamedTuple

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline

from src import config
from src.features import GROUP, PREDICTORS, TARGET, build_preprocessor
from src.prepare import CLEAN_TABLE
from src.scoring import HIGH
from src.split import TEST, TRAIN

N_FOLDS = 5
SEARCH_SEED = config.RANDOM_STATE
COMPARISON_SEEDS = (1, 2, 3)
# Whole days at random; whole days with balanced bands; single repositories with balanced bands
GROUPED, BALANCED, PLAIN = "grouped by day", "grouped, bands balanced", "plain stratified"
CLASS_WEIGHTS = (None, "balanced")

Folds = list[tuple[np.ndarray, np.ndarray]]


class ModelSpec(NamedTuple):
    """An estimator with its fixed settings and the values to search."""

    estimator: BaseEstimator
    grid: Mapping[str, Collection[Any]]


BASELINES = {
    "most_frequent": DummyClassifier(strategy="most_frequent"),
    "stratified": DummyClassifier(strategy="stratified", random_state=config.RANDOM_STATE),
}
MODELS = {
    "logistic_regression": ModelSpec(
        LogisticRegression(solver="lbfgs", max_iter=2_000),
        {"alpha": (0.1, 1, 10, 100, 1_000), "class_weight": CLASS_WEIGHTS},
    ),
    "random_forest": ModelSpec(
        RandomForestClassifier(n_estimators=300, random_state=config.RANDOM_STATE),
        {
            "min_samples_leaf": (1, 5, 20),
            "max_features": ("sqrt", 0.3),
            "class_weight": CLASS_WEIGHTS,
        },
    ),
    "gradient_boosting": ModelSpec(
        HistGradientBoostingClassifier(early_stopping=False, random_state=config.RANDOM_STATE),
        {
            "learning_rate": (0.03, 0.1),
            "max_iter": (100, 300),
            "max_leaf_nodes": (15, 31),
            "class_weight": CLASS_WEIGHTS,
        },
    ),
}


def load_training_rows() -> pd.DataFrame:
    """Read the 48 training days. The column ``row`` is the position in the analysis table."""
    return _load(TRAIN)


def load_test_rows() -> pd.DataFrame:
    """Read the 12 test days. Only ``src.final_test`` and its evaluation may call this."""
    return _load(TEST)


def _load(side: str) -> pd.DataFrame:
    table = pd.read_csv(CLEAN_TABLE, keep_default_na=False).rename_axis("row").reset_index()
    return table[table["split"] == side].reset_index(drop=True)


def build_model(
    name: str, params: Mapping[str, Any] | None = None, leave_out: Collection[str] = ()
) -> Pipeline:
    """Return an unfitted pipeline: preparation, then a baseline or a model with its settings."""
    estimator = BASELINES[name] if name in BASELINES else MODELS[name].estimator
    return Pipeline(
        [
            ("prepare", build_preprocessor(leave_out)),
            ("model", clone(estimator).set_params(**(params or {}))),
        ]
    )


def make_folds(rows: pd.DataFrame, seed: int, scheme: str = GROUPED) -> Folds:
    """Return the training and validation positions of five folds.

    The seed has no effect on ``BALANCED``: ``StratifiedGroupKFold`` only shuffles days with an
    equal spread of band counts, and there are none (docs/PROPOSAL.md, Amendment 4).
    """
    options = {"n_splits": N_FOLDS, "shuffle": True, "random_state": seed}
    if scheme == PLAIN:
        return list(StratifiedKFold(**options).split(rows, rows[TARGET]))
    splitter = {GROUPED: GroupKFold, BALANCED: StratifiedGroupKFold}[scheme](**options)
    return list(splitter.split(rows, rows[TARGET], groups=rows[GROUP]))


def predict(model: Pipeline, rows: pd.DataFrame) -> pd.DataFrame:
    """Return the predicted band and the probability of the high band for every row."""
    p_high = model.predict_proba(rows[list(PREDICTORS)])[:, list(model.classes_).index(HIGH)]
    return pd.DataFrame(
        {"predicted": model.predict(rows[list(PREDICTORS)]), "p_high": p_high}, index=rows.index
    )


def fit(model: Pipeline, rows: pd.DataFrame) -> Pipeline:
    """Fit a pipeline on the predictors only, so that no other column can leak into it."""
    return model.fit(rows[list(PREDICTORS)], rows[TARGET])
