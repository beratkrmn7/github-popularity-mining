"""Checks that the use of log1p does not depend on held-out rows."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import features, log_rule
from src.modelling import BALANCED, GROUPED, PLAIN, load_training_rows


@pytest.fixture
def skewed() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    return pd.DataFrame({"right": rng.lognormal(3, 1, 500), "even": rng.uniform(0, 9, 500)})


@pytest.mark.unit
def test_log1p_is_used_where_it_helps_or_where_it_is_fixed(skewed):
    assert log_rule.SkewnessLog1p().fit(skewed).logged_ == ("right",)
    assert log_rule.SkewnessLog1p(always=("even",)).fit(skewed).logged_ == ("right", "even")


@pytest.mark.unit
def test_decision_comes_from_the_fitted_rows_and_not_from_new_ones(skewed):
    transformer = log_rule.SkewnessLog1p().fit(skewed)
    new = pd.DataFrame({"right": [1.0, 2.0], "even": np.exp([1.0, 20.0])})

    result = transformer.transform(new)

    assert result["right"].to_list() == pytest.approx(np.log1p([1.0, 2.0]).tolist())
    assert result["even"].to_list() == new["even"].to_list()
    assert transformer.get_feature_names_out().tolist() == ["right", "even"]


@pytest.fixture(scope="module")
def checked() -> pd.DataFrame:
    return log_rule.check_folds(load_training_rows())


@pytest.mark.integration
def test_every_fold_repeats_the_stored_decision_and_gives_the_same_data(checked):
    assert checked["validation"].value_counts().to_dict() == {GROUPED: 15, PLAIN: 15, BALANCED: 5}
    assert checked["same_decision"].all()
    assert checked["same_data"].all()


@pytest.mark.integration
def test_no_fold_has_a_nearly_constant_predictor(checked):
    # The second rule of Amendment 2 that looks at the training days
    assert (checked["largest_share_of_one_value"] < 0.99).all()


@pytest.mark.integration
def test_stored_table_matches_a_new_check(checked):
    pd.testing.assert_frame_equal(pd.read_csv(log_rule.TABLE), checked)


@pytest.mark.integration
def test_only_three_predictors_depend_on_the_data(checked):
    decided_by_data = set(features.NUMERIC_PREDICTORS) - set(log_rule.FIXED_LOG)

    assert decided_by_data == {"n_topics", "age_days", "days_since_push"}
    assert (checked["gain_n_topics"] > 0).all()
    assert (checked[["gain_age_days", "gain_days_since_push"]] < 0).all().all()
