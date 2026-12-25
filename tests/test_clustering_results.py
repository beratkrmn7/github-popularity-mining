"""Checks that the stored clustering tables follow the rules and match the data."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import adjusted_rand_score

from src import clustering, config
from src.run_clustering import SUMMARY

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def summary() -> dict:
    return json.loads(SUMMARY.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def rows() -> pd.DataFrame:
    return clustering.load_rows()


@pytest.fixture(scope="module")
def labels(rows, summary) -> np.ndarray:
    fitted = clustering.kmeans(summary["k"]).fit_predict(clustering.feature_matrix(rows))
    return clustering.labels_by_size(fitted)


@pytest.fixture(scope="module")
def by_k() -> pd.DataFrame:
    return pd.read_csv(config.TABLES_DIR / "clustering_k.csv", index_col="k")


def test_every_planned_k_was_tried_and_the_rule_was_followed(by_k, summary):
    assert tuple(by_k.index) == clustering.K_VALUES
    assert summary["k"] == clustering.choose_k(by_k["silhouette"])


def test_stored_profile_matches_a_new_run(rows, labels):
    stored = pd.read_csv(config.TABLES_DIR / "cluster_profiles.csv", index_col="cluster")

    expected = clustering.numeric_profile(rows, labels)

    pd.testing.assert_frame_equal(stored, expected, check_names=False)


def test_stored_zero_rule_matches_a_new_run(rows, labels, summary):
    for name, value in clustering.zero_rule(rows, labels).items():
        assert summary[name] == pytest.approx(value), name


def test_stored_ward_agreement_matches_a_new_run(rows, labels, by_k, summary):
    values = clustering.feature_matrix(rows)
    scaled = clustering.kmeans(summary["k"]).fit(values)[0].transform(values)
    sample = clustering.ward_sample(len(rows))

    ward = clustering.cut_tree(clustering.ward_tree(scaled[sample]), summary["k"])

    stored = by_k.loc[summary["k"], "ward_ari"]
    assert adjusted_rand_score(labels[sample], ward) == pytest.approx(stored)


def test_no_stored_cluster_table_mentions_popularity():
    texts = [path.read_text(encoding="utf-8") for path in config.TABLES_DIR.glob("cluster*")]

    assert texts
    assert not any(word in text for text in texts for word in ("stars", "forks", "band", "issues"))
