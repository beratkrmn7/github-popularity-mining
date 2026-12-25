"""Checks on the scores against scikit-learn and on the bootstrap over days."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, recall_score

from src import scoring
from src.split import BANDS

pytestmark = pytest.mark.unit


@pytest.fixture
def predictions() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    n_rows = 600
    return pd.DataFrame(
        {
            "created_day": np.repeat([f"2020-01-{d:02d}" for d in range(1, 13)], n_rows // 12),
            "popularity_band": rng.choice(BANDS, n_rows, p=[0.7, 0.2, 0.1]),
            "predicted": rng.choice(BANDS, n_rows, p=[0.6, 0.3, 0.1]),
            "p_high": rng.random(n_rows).round(1),  # many ties
        }
    )


def test_scores_agree_with_scikit_learn(predictions):
    actual, predicted = predictions["popularity_band"], predictions["predicted"]

    scores = scoring.score_predictions(predictions)

    assert scores["accuracy"] == pytest.approx(accuracy_score(actual, predicted))
    assert scores["macro_f1"] == pytest.approx(f1_score(actual, predicted, average="macro"))
    assert scores["weighted_f1"] == pytest.approx(f1_score(actual, predicted, average="weighted"))
    assert scores["recall_high"] == pytest.approx(
        recall_score(actual, predicted, labels=["high"], average="macro")
    )


def test_average_precision_agrees_with_scikit_learn_with_ties_and_weights(predictions):
    is_high = (predictions["popularity_band"] == "high").to_numpy()
    p_high = predictions["p_high"].to_numpy()
    weights = np.random.default_rng(1).integers(0, 4, (len(p_high), 3)).astype(float)

    ours = scoring.average_precision(is_high, p_high, weights)

    expected = [average_precision_score(is_high, p_high, sample_weight=w) for w in weights.T]
    np.testing.assert_allclose(ours, expected)


def test_band_that_is_never_predicted_scores_zero():
    scores = scoring.scores_from_confusion(np.array([[8, 0, 0], [1, 0, 0], [1, 0, 0]]))

    assert scores["precision_high"] == scores["f1_high"] == 0
    assert scores["accuracy"] == 0.8


def test_bootstrap_scores_whole_days(predictions):
    """With identical days every resample is a copy of the sample, so nothing varies."""
    one_day = predictions.head(50)
    days = [one_day.assign(created_day=f"2020-01-{d:02d}") for d in range(1, 13)]

    resamples = scoring.day_bootstrap(pd.concat(days, ignore_index=True), n_resamples=20)

    assert resamples.std().max() == pytest.approx(0, abs=1e-12)
    assert resamples["macro_f1"][0] == pytest.approx(scoring.score_predictions(one_day)["macro_f1"])


def test_intervals_contain_the_value_and_are_reproducible(predictions):
    first = scoring.with_intervals(predictions, n_resamples=400)

    assert (first["low"] <= first["value"]).all() and (first["value"] <= first["high"]).all()
    pd.testing.assert_frame_equal(first, scoring.with_intervals(predictions, n_resamples=400))
