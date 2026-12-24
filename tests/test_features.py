"""Checks on the list of predictors and on the preprocessing."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import features
from src.clean import COLUMNS
from src.prepare import CLEAN_TABLE
from src.split import TRAIN

MAX_SHARE_OF_ONE_VALUE = 0.99


@pytest.fixture(scope="module")
def training_rows() -> pd.DataFrame:
    table = pd.read_csv(CLEAN_TABLE, keep_default_na=False)
    return table[table["split"] == TRAIN]


@pytest.mark.unit
def test_every_column_has_exactly_one_role():
    roles = (features.TARGET, features.GROUP, *features.PREDICTORS, *features.NOT_PREDICTORS)

    assert sorted(roles) == sorted((*COLUMNS, "split"))


@pytest.mark.unit
def test_course_minimum_of_predictors_is_met():
    assert len(features.NUMERIC_PREDICTORS) >= 4
    assert len(features.CATEGORICAL_PREDICTORS) >= 3


@pytest.mark.integration
def test_log_is_used_exactly_where_it_brings_skewness_closer_to_zero(training_rows):
    values = training_rows[list(features.NUMERIC_PREDICTORS)]
    helps = np.log1p(values).skew().abs() < values.skew().abs()

    assert set(helps[helps].index) == set(features.LOG_PREDICTORS)


@pytest.mark.integration
def test_no_predictor_is_nearly_constant_on_the_training_days(training_rows):
    for name in features.PREDICTORS:
        share = training_rows[name].value_counts(normalize=True).iloc[0]
        assert share <= MAX_SHARE_OF_ONE_VALUE, name


@pytest.mark.integration
def test_matrix_is_scaled_and_has_no_gaps(training_rows):
    matrix = features.build_preprocessor().fit_transform(training_rows)
    n_numeric = len(features.NUMERIC_PREDICTORS)

    assert np.isfinite(matrix).all()
    assert matrix[:, :n_numeric].mean(axis=0) == pytest.approx(np.zeros(n_numeric), abs=1e-9)
    assert matrix[:, :n_numeric].std(axis=0) == pytest.approx(np.ones(n_numeric))


@pytest.mark.integration
def test_marks_and_popularity_never_reach_the_matrix(training_rows):
    preprocessor = features.build_preprocessor().fit(training_rows)
    others = [features.TARGET, features.GROUP, *features.NOT_PREDICTORS]

    without = preprocessor.transform(training_rows.assign(**dict.fromkeys(others)))

    np.testing.assert_array_equal(without, preprocessor.transform(training_rows))


@pytest.mark.integration
def test_unseen_and_rare_levels_share_one_column(training_rows):
    preprocessor = features.build_preprocessor().fit(training_rows)
    row = training_rows.head(1)
    shares = training_rows["language"].value_counts(normalize=True)
    rare_level = shares.index[shares < features.RARE_LEVEL_SHARE][0]

    unseen = preprocessor.transform(row.assign(language="Not a language"))
    rare = preprocessor.transform(row.assign(language=rare_level))

    names = list(preprocessor.get_feature_names_out())
    assert unseen[0, names.index("language_infrequent_sklearn")] == 1
    np.testing.assert_array_equal(unseen, rare)


@pytest.mark.integration
def test_unknown_value_of_a_two_level_predictor_is_an_error(training_rows):
    preprocessor = features.build_preprocessor().fit(training_rows)

    with pytest.raises(ValueError, match="unknown categories"):
        preprocessor.transform(training_rows.head(1).assign(owner_type="Bot"))
