"""Checks on the clustering functions with small tables."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import adjusted_rand_score

from src import clustering as cl
from src.features import NUMERIC_PREDICTORS

N_ROWS = 300


@pytest.fixture
def rows() -> pd.DataFrame:
    """Three clearly separate groups that differ in every numeric feature."""
    rng = np.random.default_rng(0)
    group = np.repeat([0, 1, 2], N_ROWS // 3)
    numeric = {name: 10.0 ** (group + 1) + rng.random(N_ROWS) for name in NUMERIC_PREDICTORS}
    return pd.DataFrame(
        {
            **numeric,
            "created_day": np.tile([f"2020-01-{d:02d}" for d in range(1, 11)], N_ROWS // 10),
            "language": rng.choice(["Python", "Go", "C"], N_ROWS),
            "license": "MIT",
            "owner_type": rng.choice(["User", "Organization"], N_ROWS),
            "has_homepage": rng.choice([True, False], N_ROWS),
            "has_wiki": rng.choice([True, False], N_ROWS),
        }
    )


@pytest.mark.integration
def test_no_measure_of_popularity_is_loaded():
    popularity = {"popularity_band", "stars", "forks", "open_issues"}

    rows = cl.load_rows()

    assert popularity.isdisjoint(rows.columns)
    assert rows["created_day"].nunique() == 48


@pytest.mark.unit
def test_log_is_applied_to_the_skewed_features_only(rows):
    values = cl.feature_matrix(rows)

    np.testing.assert_allclose(values["size_kb"], np.log1p(rows["size_kb"]))
    np.testing.assert_allclose(values["age_days"], rows["age_days"])


@pytest.mark.unit
def test_two_level_columns_become_zero_and_one(rows):
    values = cl.feature_matrix(rows, with_two_level=True)

    assert list(values.columns[-3:]) == ["owner_type", "has_homepage", "has_wiki"]
    assert (values["owner_type"] == (rows["owner_type"] == "Organization")).all()


@pytest.mark.unit
def test_clusters_are_numbered_by_size():
    labels = cl.labels_by_size(np.array([5, 5, 2, 2, 2, 9]))

    assert labels.tolist() == [2, 2, 1, 1, 1, 3]


@pytest.mark.unit
@pytest.mark.parametrize(
    ("silhouettes", "expected"),
    [({2: 0.30, 3: 0.40, 4: 0.35}, 3), ({2: 0.391, 3: 0.40, 4: 0.399}, 2)],
)
def test_smallest_k_close_to_the_best_is_chosen(silhouettes, expected):
    assert cl.choose_k(pd.Series(silhouettes)) == expected


@pytest.mark.unit
def test_separate_groups_are_found_and_stable(rows):
    values = cl.feature_matrix(rows)
    reference = cl.kmeans(3).fit_predict(values)

    assert adjusted_rand_score(np.repeat([0, 1, 2], N_ROWS // 3), reference) == 1
    assert cl.ari_of_resample(values, rows["created_day"], reference, 3, seed=1) == 1


@pytest.mark.unit
def test_resample_holds_whole_days(rows):
    drawn = rows["created_day"].iloc[cl.draw_days(rows["created_day"], seed=3)]

    counts = drawn.value_counts()

    assert (counts % 30 == 0).all()
    assert len(drawn) == N_ROWS
    assert drawn.nunique() < 10


@pytest.mark.unit
def test_ward_finds_the_same_groups(rows):
    values = cl.feature_matrix(rows)

    ward = cl.cut_tree(cl.ward_tree(values.to_numpy()), 3)

    assert adjusted_rand_score(np.repeat([0, 1, 2], N_ROWS // 3), ward) == 1


@pytest.mark.unit
def test_ward_sample_has_no_row_twice():
    sample = cl.ward_sample(20_000)

    assert len(np.unique(sample)) == cl.WARD_ROWS
    assert len(cl.ward_sample(10)) == 10


@pytest.mark.unit
def test_zero_rule_detects_clusters_that_only_repeat_the_zeros():
    rows = pd.DataFrame({"n_topics": [0, 0, 3, 4], "description_length": [0, 5, 0, 7]})

    repeated = cl.zero_rule(rows, np.array([1, 1, 2, 2]))
    unrelated = cl.zero_rule(
        pd.concat([rows] * 2, ignore_index=True), np.array([1, 1, 1, 1, 2, 2, 2, 2])
    )

    assert repeated["only_zero_or_not"]
    assert unrelated["share_placed_by_zero_rule"] == 0.5
    assert not unrelated["only_zero_or_not"]


@pytest.mark.unit
def test_profiles_use_the_original_scale(rows):
    labels = np.repeat([1, 2, 3], N_ROWS // 3)

    profile = cl.numeric_profile(rows, labels)
    categories = cl.category_profile(rows, labels)

    assert profile.loc[2, "size_kb_median"] == rows["size_kb"][100:200].median()
    assert profile["percent"].sum() == pytest.approx(100)
    assert categories.loc["license"].to_numpy() == pytest.approx(100)


@pytest.mark.unit
def test_leave_one_out_drops_one_feature_at_a_time():
    assert cl.leave_one_out(["a", "b"]) == {"a": ["b"], "b": ["a"]}
