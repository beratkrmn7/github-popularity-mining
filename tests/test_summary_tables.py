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
        **summary_tables.pooled_year_facts(table),
        **summary_tables.early_push_facts(table),
        **summary_tables.anomaly_facts(),
        **summary_tables.description_facts(table),
        **summary_tables.review_facts(folds),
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


def test_early_pushes_are_counted_by_time_and_by_calendar_day() -> None:
    table = pd.DataFrame(
        {
            # later push, earlier time on the same day, 4 days earlier, 9 days earlier (test)
            "age_days": [100, 100, 100, 100],
            "days_since_push": [20, 100, 104, 109],
            "pushed_before_created": [False, True, True, True],
            "split": ["train", "train", "train", "test"],
        }
    )

    facts = {name: value for name, (value, _) in summary_tables.early_push_facts(table).items()}

    assert facts == {
        "pushed_before_created_train": 2,
        "pushed_on_earlier_day": 2,
        "pushed_most_days_earlier": 9,
        "pushed_on_earlier_day_train": 1,
        "pushed_most_days_earlier_train": 4,
    }


def test_early_pushes_agree_with_the_raw_times(facts: pd.Series) -> None:
    raw = pd.read_csv(config.RAW_DIR / "repositories_raw.csv")
    raw = raw[raw["stars"] >= config.MIN_STARS]
    created, pushed = (pd.to_datetime(raw[name], utc=True) for name in ("created_at", "pushed_at"))
    days_earlier = (created.dt.normalize() - pushed.dt.normalize()).dt.days

    assert facts["pushed_before_created"] == (pushed < created).sum()
    assert facts["pushed_on_earlier_day"] == (days_earlier > 0).sum()
    assert facts["pushed_most_days_earlier"] == days_earlier.max()


def test_mean_of_yearly_scores_is_not_the_pooled_score(facts: pd.Series) -> None:
    """Without weights the pooled score is the stored one. The weighted mean of the yearly scores
    is another quantity: it is close to the pooled score but not equal to it."""
    everything = pd.read_csv(config.TABLES_DIR / "cv_without_empty_like.csv", index_col="rows")

    assert facts["year_mix_pooled_macro_f1_train"] == pytest.approx(
        everything.loc["all repositories", "macro_f1"]
    )
    for side in ("train", "test"):
        yearly, pooled = (
            facts[f"year_mix_macro_f1_{side}"],
            facts[f"year_mix_pooled_macro_f1_{side}"],
        )
        assert yearly != pytest.approx(pooled, abs=1e-4)
        assert yearly == pytest.approx(pooled, abs=0.005)
