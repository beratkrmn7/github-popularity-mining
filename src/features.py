"""Predictors and the preprocessing that is fitted inside each training fold.

The rules were fixed in docs/PROPOSAL.md, Amendment 2, and applied to the training days only.
"""

from __future__ import annotations

from collections.abc import Collection

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

TARGET = "popularity_band"
GROUP = "created_day"

# log1p brings the skewness of these closer to zero on the training days
LOG_PREDICTORS = ("size_kb", "n_topics", "description_length")
UNCHANGED_PREDICTORS = ("age_days", "days_since_push")
NUMERIC_PREDICTORS = (*UNCHANGED_PREDICTORS, *LOG_PREDICTORS)

MULTI_LEVEL_PREDICTORS = ("language", "license")
# The first level is the reference category
TWO_LEVEL_PREDICTORS = {
    "owner_type": ("User", "Organization"),
    "has_homepage": (False, True),
    "has_wiki": (False, True),
}
CATEGORICAL_PREDICTORS = (*MULTI_LEVEL_PREDICTORS, *TWO_LEVEL_PREDICTORS)
PREDICTORS = (*NUMERIC_PREDICTORS, *CATEGORICAL_PREDICTORS)

# Stored next to the predictors, but never given to a model of the popularity band
NOT_PREDICTORS = {
    "stars": "source of the target",
    "forks": "reflects the same attention as stars",
    "open_issues": "reflects the same attention as stars",
    "archived": "description only",
    "pushed_before_created": "mark for unusual dates",
    "is_empty_like": "mark for near-duplicates",
    "split": "side of the train/test split",
}

RARE_LEVEL_SHARE = 0.01


def build_preprocessor(leave_out: Collection[str] = ()) -> ColumnTransformer:
    """Scale the numeric predictors and one-hot encode the categorical ones.

    ``language`` and ``license`` keep a column for every common level and have no reference
    category, because the linear model is regularised and a dropped level would then influence the
    result. Rare levels share one column, and levels unseen in training are sent there too. An
    unknown value of a two-level predictor raises an error, because the data hold only two.

    ``leave_out`` names numeric predictors that the model must not see.
    """
    unknown = set(leave_out) - set(NUMERIC_PREDICTORS)
    if unknown:
        raise ValueError(f"Not a numeric predictor: {', '.join(sorted(unknown))}.")
    unchanged = [name for name in UNCHANGED_PREDICTORS if name not in leave_out]
    logged = [name for name in LOG_PREDICTORS if name not in leave_out]
    log_scale = make_pipeline(
        FunctionTransformer(np.log1p, feature_names_out="one-to-one"), StandardScaler()
    )
    common_levels = OneHotEncoder(
        min_frequency=RARE_LEVEL_SHARE, handle_unknown="infrequent_if_exist", sparse_output=False
    )
    two_levels = OneHotEncoder(
        categories=[list(levels) for levels in TWO_LEVEL_PREDICTORS.values()],
        drop="first",
        sparse_output=False,
    )
    return ColumnTransformer(
        [
            ("unchanged", StandardScaler(), unchanged),
            ("log", log_scale, logged),
            ("levels", common_levels, list(MULTI_LEVEL_PREDICTORS)),
            ("two_levels", two_levels, list(TWO_LEVEL_PREDICTORS)),
        ],
        verbose_feature_names_out=False,
    )
