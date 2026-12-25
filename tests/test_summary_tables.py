"""The summary tables that the report quotes must follow from the stored results."""

import pandas as pd
import pytest

from src import config, summary_tables


@pytest.fixture(scope="module")
def facts() -> pd.Series:
    return pd.read_csv(summary_tables.FACTS, index_col="fact")["value"].astype(float)


def test_cv_summary_gives_mean_and_sample_sd_per_run() -> None:
    folds = pd.DataFrame(
        {
            "model": "random_forest",
            "validation": summary_tables.GROUPED,
            "predictors": "all",
            "seed": 1,
            "fold": [1, 2, 3],
            "macro_f1": [0.40, 0.42, 0.44],
        }
    )

    row = summary_tables.cv_summary(folds).loc["random_forest"]

    assert row["folds"] == 3
    assert row["macro_f1_mean"] == pytest.approx(0.42)
    assert row["macro_f1_sd"] == pytest.approx(0.02)


def test_stored_cv_summary_and_importance_match_the_folds() -> None:
    folds = pd.read_csv(config.TABLES_DIR / "cv_fold_scores.csv")
    drops = pd.read_csv(config.TABLES_DIR / "permutation_importance.csv")
    stored_runs = pd.read_csv(config.TABLES_DIR / "cv_summary.csv", index_col="run")
    stored_drops = pd.read_csv(
        config.TABLES_DIR / "permutation_importance_summary.csv", index_col="predictor"
    )

    pd.testing.assert_frame_equal(summary_tables.cv_summary(folds), stored_runs)
    pd.testing.assert_frame_equal(summary_tables.importance_summary(drops), stored_drops)


def test_stored_facts_match_a_new_computation(facts: pd.Series) -> None:
    table = pd.read_csv(summary_tables.CLEAN_TABLE, keep_default_na=False)
    folds = pd.read_csv(config.TABLES_DIR / "cv_fold_scores.csv")

    fresh = {
        **summary_tables.collection_facts(),
        **summary_tables.sample_facts(table),
        **summary_tables.owner_facts(table),
        **summary_tables.clustering_facts(),
        **summary_tables.classification_facts(table, folds),
        **summary_tables.year_facts(table),
        **summary_tables.anomaly_facts(),
    }

    assert set(fresh) == set(facts.index)
    for name, (value, _) in fresh.items():
        assert facts[name] == pytest.approx(value, rel=1e-6), name


def test_stored_scores_of_always_low_match_a_new_computation() -> None:
    table = pd.read_csv(summary_tables.CLEAN_TABLE, keep_default_na=False)
    stored = pd.read_csv(config.TABLES_DIR / "test_scores_always_low.csv", index_col="score")

    pd.testing.assert_frame_equal(summary_tables.always_low_scores(table), stored)
    assert stored.loc["recall_high", "value"] == 0


def test_band_counts_add_up(facts: pd.Series) -> None:
    assert facts[["low", "medium", "high"]].sum() == facts["rows"]
    assert facts["rows_train"] + facts["rows_test"] == facts["rows"]
    assert facts["days_train"] + facts["days_test"] == facts["days"]
