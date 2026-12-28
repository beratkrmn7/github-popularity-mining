"""Unit tests for the anomaly detection."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from src import anomaly, run_anomaly

pytestmark = pytest.mark.unit


@pytest.fixture
def rows() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    stars = rng.integers(10, 200, 400)
    return pd.DataFrame(
        {
            "stars": stars,
            "forks": stars // 5,
            "open_issues": rng.integers(0, 5, 400),
            "age_days": rng.choice([400, 900, 1500], 400),
        }
    )


def test_features_are_standardised_and_leave_out_forks_per_star(rows):
    values = anomaly.feature_matrix(rows)

    assert list(values) == ["stars", "forks", "open_issues", "age_days"]
    assert values.mean().to_numpy() == pytest.approx(np.zeros(4), abs=1e-9)
    assert values.std(ddof=0).to_numpy() == pytest.approx(np.ones(4))
    order = values["stars"].corr(np.log1p(rows["stars"]))
    assert order == pytest.approx(1)


def test_flag_takes_the_highest_scores_and_keeps_ties_together():
    scores = np.array([1.0, 5.0, 3.0, 3.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0])

    assert anomaly.flag(scores, 0.1).tolist() == [False, True] + [False] * 8
    assert np.flatnonzero(anomaly.flag(scores, 0.2)).tolist() == [1, 2, 3]


@pytest.mark.parametrize("method", list(anomaly.METHODS))
def test_both_methods_give_the_highest_score_to_an_obvious_anomaly(rows, method):
    strange = rows.assign(forks=rows["forks"].where(rows.index != 7, 50_000))

    scores = anomaly.METHODS[method](anomaly.feature_matrix(strange))

    assert int(np.argmax(scores)) == 7


def test_jaccard_and_its_value_by_chance():
    first = np.array([True] * 10 + [False] * 90)
    second = np.array([False] * 5 + [True] * 10 + [False] * 85)

    assert anomaly.jaccard(first, second) == pytest.approx(5 / 15)
    # 10 * 10 / 100 = 1 shared row is expected, out of 19 in either set
    assert anomaly.chance_jaccard(first, second) == pytest.approx(1 / 19)


def test_exchange_changes_only_the_stars_of_the_drawn_rows(rows):
    changed, drawn = anomaly.exchange_stars(rows, seed=1, share=0.1)

    assert len(np.unique(drawn)) == 40
    others = np.setdiff1d(np.arange(len(rows)), drawn)
    pd.testing.assert_frame_equal(changed.iloc[others], rows.iloc[others])
    pd.testing.assert_frame_equal(changed.drop(columns="stars"), rows.drop(columns="stars"))
    assert set(changed["stars"]) <= set(rows["stars"])


def test_exchange_never_uses_the_row_itself_as_donor():
    rows = pd.DataFrame({"stars": np.arange(10, 60)})

    for seed in range(20):
        changed, drawn = anomaly.exchange_stars(rows, seed, share=0.5)
        assert (changed["stars"].to_numpy()[drawn] != rows["stars"].to_numpy()[drawn]).all()


def test_size_and_direction_of_a_change():
    before = pd.Series([10, 10, 10, 10, 300, 2000])
    after = pd.Series([10, 29, 30, 100, 10, 10])

    assert anomaly.size_of_change(before, after).tolist() == [
        "below 3",
        "below 3",
        "3 to 10",
        "3 to 10",
        "above 10",
        "above 10",
    ]
    assert anomaly.direction_of_change(before, after).tolist() == [
        "same",
        "more stars",
        "more stars",
        "more stars",
        "fewer stars",
        "fewer stars",
    ]


def test_extreme_in_one_value_looks_at_each_count_alone():
    up = np.arange(200)
    rows = pd.DataFrame({"stars": up, "forks": np.roll(up, 100), "open_issues": up[::-1]})

    assert np.flatnonzero(anomaly.extreme_in_one_value(rows)).tolist() == [0, 1, 98, 99, 198, 199]


def test_patterns_compare_the_counts_with_the_stars():
    rows = pd.DataFrame({"stars": [10, 10, 50], "forks": [11, 0, 10], "open_issues": [0, 11, 50]})

    marks = anomaly.patterns(rows)

    assert marks["more forks than stars"].tolist() == [True, False, False]
    assert marks["no forks"].tolist() == [False, True, False]
    assert marks["more open issues than stars"].tolist() == [False, True, False]


def test_examples_are_rounded_and_show_neither_id_nor_day():
    assert anomaly.round_to_two_digits(pd.Series([0, 7, 1234, 0.0567])).tolist() == [
        0,
        7,
        1200,
        0.057,
    ]
    assert not {"created_day", "repo_id", "age_days"} & set(anomaly.EXAMPLE_COLUMNS)


def test_every_row_is_in_exactly_one_category():
    before = pd.Series([10, 20, 30, 40, 50])
    after = pd.Series([15, 20, 30, 40, 50])

    categories = anomaly.category_of(before, after, selected=np.array([0, 2]))

    assert categories.tolist() == [
        anomaly.CHANGED,
        anomaly.NOT_SELECTED,
        anomaly.IDENTICAL,
        anomaly.NOT_SELECTED,
        anomaly.NOT_SELECTED,
    ]
    assert set(categories) <= set(anomaly.CATEGORIES)


def test_a_changed_row_that_was_not_selected_is_an_error():
    with pytest.raises(ValueError, match="not selected"):
        anomaly.category_of(pd.Series([1, 2]), pd.Series([1, 3]), selected=np.array([0]))


@pytest.fixture
def one_repetition(monkeypatch):
    """Run the check once on a small table in which two selected rows keep their stars."""
    counts = pd.DataFrame(
        {
            "stars": np.random.default_rng(3).integers(10, 500, 300),
            "forks": np.random.default_rng(4).integers(0, 50, 300),
            "open_issues": 0,
            "age_days": 500,
        }
    )
    exchanged, selected = anomaly.exchange_stars(counts, seed=2, share=0.05)
    exchanged.loc[selected[:2], "stars"] = counts.loc[selected[:2], "stars"]
    monkeypatch.setattr(anomaly, "exchange_stars", lambda *_: (exchanged, selected))
    flags = {name: np.zeros(300, dtype=bool) for name in anomaly.METHODS}
    return counts, exchanged, selected, run_anomaly.check_once(counts, flags, seed=2)


def test_both_areas_under_the_curve_match_scikit_learn(one_repetition):
    counts, exchanged, selected, checked = one_repetition
    scores = anomaly.lof_scores(anomaly.feature_matrix(exchanged))
    is_changed = counts["stars"].ne(exchanged["stars"])
    is_selected = np.isin(np.arange(len(counts)), selected)

    result = run_anomaly.summarise_check(checked).loc["lof"]

    # Changed rows against all rows with their old stars, and selected against other rows
    assert result["roc_auc"] == pytest.approx(roc_auc_score(is_changed, scores))
    assert result["selected_roc_auc"] == pytest.approx(roc_auc_score(is_selected, scores))


def test_categories_are_exhaustive_and_keep_every_flag(one_repetition):
    counts, exchanged, selected, checked = one_repetition

    table = run_anomaly.count_categories(checked, len(counts))

    assert table.index.tolist() == list(anomaly.CATEGORIES)
    assert table["rows"].tolist() == [len(selected) - 2, 2, len(counts) - len(selected)]
    for name, method in anomaly.METHODS.items():
        flagged = anomaly.flag(method(anomaly.feature_matrix(exchanged)))
        assert table[f"{name}_flagged"].sum() == flagged.sum()


def test_rates_use_the_rows_that_they_name(one_repetition):
    *_, selected, checked = one_repetition

    result = run_anomaly.summarise_check(checked)

    assert (result["selected_rows"] == len(selected)).all()
    assert (result["changed_rows"] == len(selected) - 2).all()
    assert (result["unchanged_draws"] == 2).all()
    assert result["flagged_percent"].to_list() == pytest.approx(
        (100 * result["flagged"] / result["changed_rows"]).to_list()
    )
    assert result["selected_flagged_percent"].to_list() == pytest.approx(
        (100 * result["selected_flagged"] / result["selected_rows"]).to_list()
    )
