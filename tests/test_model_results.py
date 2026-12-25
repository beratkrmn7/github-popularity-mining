"""Checks that the stored classification results follow the rules and match each other."""

from __future__ import annotations

import json

import pandas as pd
import pytest

from src import compare, config, evaluation, final_test, tune
from src.modelling import BALANCED, COMPARISON_SEEDS, GROUPED, MODELS
from src.prepare import CLEAN_TABLE
from src.provenance import fingerprint
from src.scoring import score_predictions, with_intervals
from src.split import TRAIN

pytestmark = pytest.mark.integration


def load_json(path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def table() -> pd.DataFrame:
    return pd.read_csv(CLEAN_TABLE, keep_default_na=False)


@pytest.fixture(scope="module")
def scores() -> pd.DataFrame:
    return pd.read_csv(compare.FOLD_SCORES)


@pytest.fixture(scope="module")
def held_out() -> pd.DataFrame:
    return pd.read_csv(compare.HELD_OUT)


def test_best_settings_are_the_best_of_the_whole_grid():
    results = pd.read_csv(tune.SEARCH_RESULTS)
    best = load_json(tune.BEST_SETTINGS)

    assert results["model"].value_counts().to_dict() == {
        "gradient_boosting": 16,
        "random_forest": 12,
        "logistic_regression": 10,
    }
    for name, rows in results.groupby("model"):
        assert best[name]["macro_f1"] == pytest.approx(rows["macro_f1_mean"].max())


def test_every_planned_fit_is_scored_once(scores):
    planned = {tuple(run) for run in compare.planned_runs()}

    assert set(scores[compare.RUN_KEYS].itertuples(index=False, name=None)) == planned
    assert len(scores) == len(planned)


def test_balanced_folds_repeat_the_result_of_the_search(scores):
    means = scores[scores["validation"] == BALANCED].groupby("model")["macro_f1"].mean()

    for name, best in load_json(tune.BEST_SETTINGS).items():
        assert means[name] == pytest.approx(best["macro_f1"], abs=1e-6)


def test_choice_follows_the_rule(scores):
    choice = load_json(compare.SELECTED_MODEL)
    best = load_json(tune.BEST_SETTINGS)

    assert choice["model"] == compare.choose_model(scores)
    assert choice["params"] == best[choice["model"]]["params"]
    assert choice["made_with"] == fingerprint()


def test_held_out_predictions_cover_every_training_row_once_per_repetition(held_out, table):
    training_rows = table.index[table["split"] == TRAIN].to_list()

    assert sorted(held_out["seed"].unique()) == list(COMPARISON_SEEDS)
    for _, repetition in held_out.groupby("seed"):
        assert sorted(repetition["row"]) == training_rows


def test_stored_predictions_give_the_stored_fold_scores(held_out, table, scores):
    joined = evaluation.join_rows(held_out, table)
    chosen = load_json(compare.SELECTED_MODEL)["model"]
    of_model = scores[
        (scores["model"] == chosen)
        & (scores["validation"] == GROUPED)
        & (scores["predictors"] == compare.ALL)
    ].set_index(["seed", "fold"])

    for key, fold in joined.groupby(["seed", "fold"]):
        recomputed = score_predictions(fold)
        assert recomputed == pytest.approx(of_model.loc[key, list(recomputed)].to_dict(), abs=1e-4)


def test_year_table_matches_the_stored_predictions(held_out, table):
    stored = pd.read_csv(config.TABLES_DIR / "cv_by_year.csv", index_col="rows")

    expected = evaluation.by_year(evaluation.join_rows(held_out, table))

    assert stored["high"].sum() == (table.loc[table["split"] == TRAIN, "stars"] >= 1_000).sum()
    assert stored["macro_f1"].to_list() == pytest.approx(expected["macro_f1"].to_list())


def test_importance_covers_every_fold_and_predictor():
    drops = pd.read_csv(config.TABLES_DIR / "permutation_importance.csv")

    assert (drops.groupby("predictor").size() == 15).all()
    assert drops["predictor"].nunique() == 10


def test_every_model_was_timed():
    times = pd.read_csv(config.TABLES_DIR / "training_time.csv", index_col="model")

    assert set(times.index) == set(MODELS)
    assert (times["median_s"] > 0).all()


@pytest.fixture(scope="module")
def test_rows(table) -> pd.DataFrame:
    return evaluation.join_rows(pd.read_csv(final_test.TEST_PREDICTIONS), table)


def test_test_run_used_the_chosen_model_and_every_test_row(test_rows, table):
    choice = load_json(compare.SELECTED_MODEL)
    run = load_json(final_test.TEST_RUN)

    assert (run["model"], run["params"]) == (choice["model"], choice["params"])
    evaluation.require_whole_test_set(test_rows, table)
    assert run["test_rows"] == len(test_rows)


def test_stored_test_scores_come_from_the_stored_predictions(test_rows):
    stored = pd.read_csv(config.TABLES_DIR / "test_scores.csv", index_col=0)
    confusion = pd.read_csv(config.TABLES_DIR / "test_confusion.csv", index_col="actual")

    pd.testing.assert_frame_equal(stored, with_intervals(test_rows))
    assert (
        confusion.to_numpy().tolist() == evaluation.confusion_table(test_rows).to_numpy().tolist()
    )
