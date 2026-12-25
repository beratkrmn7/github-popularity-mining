"""Checks on the pipelines, the folds, the choice of the model and the guard of the test set."""

from __future__ import annotations

import json
import subprocess

import numpy as np
import pandas as pd
import pytest

from src import compare, evaluation, explain, final_test, modelling, tune
from src.features import PREDICTORS, TARGET
from src.prepare import SPLIT_DAYS
from src.provenance import fingerprint
from src.split import BANDS, TRAIN

N_DAYS = 20
ROWS_PER_DAY = 30


@pytest.fixture(scope="module")
def rows() -> pd.DataFrame:
    """A small table in which larger repositories are more popular."""
    rng = np.random.default_rng(0)
    n_rows = N_DAYS * ROWS_PER_DAY
    band = rng.choice([0, 1, 2], n_rows, p=[0.7, 0.2, 0.1])
    days = pd.date_range("2019-03-01", periods=N_DAYS, freq="100D").strftime("%Y-%m-%d")
    return pd.DataFrame(
        {
            "row": np.arange(n_rows) + 7,
            "created_day": np.repeat(days, ROWS_PER_DAY),
            "age_days": np.repeat(np.arange(N_DAYS) * 100 + 400, ROWS_PER_DAY),
            "days_since_push": rng.integers(0, 400, n_rows),
            "size_kb": (10.0 ** (band * 2) * rng.uniform(1, 3, n_rows)).astype(int),
            "n_topics": rng.integers(0, 5, n_rows),
            "description_length": rng.integers(0, 90, n_rows),
            "language": rng.choice(["Python", "Go"], n_rows),
            "license": rng.choice(["MIT", "No license"], n_rows),
            "owner_type": rng.choice(["User", "Organization"], n_rows),
            "has_homepage": rng.choice([True, False], n_rows),
            "has_wiki": rng.choice([True, False], n_rows),
            "is_empty_like": rng.choice([True, False], n_rows, p=[0.1, 0.9]),
            "stars": np.array([20, 300, 4_000])[band],
            TARGET: np.array(BANDS)[band],
        }
    )


@pytest.mark.unit
@pytest.mark.parametrize("seed", modelling.COMPARISON_SEEDS)
def test_no_day_is_on_both_sides_of_a_grouped_fold(rows, seed):
    for train, held_out in modelling.make_folds(rows, seed):
        days = rows["created_day"]
        assert set(days.iloc[train]).isdisjoint(days.iloc[held_out])


@pytest.mark.unit
def test_every_row_is_held_out_once_in_each_scheme(rows):
    for scheme in (modelling.GROUPED, modelling.BALANCED, modelling.PLAIN):
        held_out = np.concatenate([part for _, part in modelling.make_folds(rows, 1, scheme)])
        assert sorted(held_out) == list(range(len(rows)))


@pytest.mark.integration
def test_repetitions_have_different_folds_unlike_the_balanced_scheme():
    rows = modelling.load_training_rows()

    def division(seed: int, scheme: str) -> set[frozenset[str]]:
        folds = modelling.make_folds(rows, seed, scheme)
        return {frozenset(rows["created_day"].iloc[held_out]) for _, held_out in folds}

    first, second, third = (division(s, modelling.GROUPED) for s in modelling.COMPARISON_SEEDS)
    assert first.isdisjoint(second) and first.isdisjoint(third) and second.isdisjoint(third)
    assert division(1, modelling.BALANCED) == division(2, modelling.BALANCED)


@pytest.mark.integration
def test_training_rows_hold_exactly_the_training_days():
    days = pd.read_csv(SPLIT_DAYS)

    train = modelling.load_training_rows()

    assert set(train["created_day"]) == set(days.loc[days["split"] == TRAIN, "created_day"])
    assert train["created_day"].nunique() == 48


@pytest.mark.unit
def test_models_see_the_predictors_only(rows):
    model = modelling.fit(modelling.build_model("logistic_regression"), rows)

    assert list(model.feature_names_in_) == list(PREDICTORS)


@pytest.mark.unit
def test_left_out_predictor_does_not_change_a_prediction(rows):
    model = modelling.build_model("logistic_regression", leave_out=("days_since_push",))
    modelling.fit(model, rows)

    changed = modelling.predict(model, rows.assign(days_since_push=99_999))

    pd.testing.assert_frame_equal(changed, modelling.predict(model, rows))


@pytest.mark.unit
def test_unknown_left_out_predictor_is_an_error():
    with pytest.raises(ValueError, match="Not a numeric predictor"):
        modelling.build_model("logistic_regression", leave_out=("stars",))


@pytest.mark.unit
def test_probability_belongs_to_the_high_band(rows):
    model = modelling.fit(modelling.build_model("logistic_regression", {"alpha": 0.1}), rows)

    p_high = modelling.predict(model, rows)["p_high"]

    assert p_high[rows[TARGET] == "high"].min() > p_high[rows[TARGET] == "low"].max()


@pytest.mark.unit
def test_search_tries_the_whole_grid(rows):
    found = tune.search("logistic_regression", rows, n_workers=1)
    results = tune.summarise("logistic_regression", found)
    best = tune.best_settings("logistic_regression", found)

    assert len(results) == 10
    assert best["macro_f1"] == pytest.approx(results["macro_f1_mean"].max())
    assert json.loads(results["settings"].iloc[0]).keys() == {"alpha", "class_weight"}
    assert best["at_edge_of_grid"] == (["alpha"] if best["params"]["alpha"] in (0.1, 1_000) else [])


@pytest.fixture(scope="module")
def predictions(rows) -> pd.DataFrame:
    wanted = ("most_frequent", "logistic_regression")
    runs = [run for run in compare.planned_runs() if run.model in wanted]
    return compare.run_all(rows, runs, {}, n_workers=1)


@pytest.mark.unit
def test_plan_holds_every_model_seed_and_fold():
    runs = compare.planned_runs()

    assert len(runs) == len(set(runs)) == (5 + 5 + 3) * 15 + 5 * 5


@pytest.mark.unit
def test_baseline_never_finds_the_high_band(predictions):
    scores = compare.main_comparison(compare.score_folds(predictions))

    assert scores.loc["most_frequent", "recall_high"] == 0
    assert scores.loc["logistic_regression", "macro_f1"] > 0.9


@pytest.mark.unit
def test_error_counts_cover_all_repetitions(predictions, rows):
    main_runs = predictions[
        (predictions["validation"] == modelling.GROUPED)
        & (predictions["predictors"] == compare.ALL)
    ]

    counts = compare.count_errors(main_runs)

    assert (counts.groupby("model")[list(BANDS)].sum().sum(axis=1) == 3 * len(rows)).all()


@pytest.mark.unit
def test_model_with_the_best_mean_is_chosen_and_baselines_are_not():
    scores = pd.DataFrame(
        {
            "model": ["stratified", *modelling.MODELS],
            "validation": modelling.GROUPED,
            "predictors": compare.ALL,
            "seed": 1,
            "fold": 0,
            "macro_f1": [0.9, 0.3, 0.5, 0.4],
        }
    )

    assert compare.choose_model(scores) == "random_forest"


@pytest.mark.unit
def test_fold_description_counts_every_day_and_row_once_per_repetition(rows):
    folds = compare.describe_folds(rows)
    totals = folds.groupby(["validation", "seed"]).sum()

    assert (totals[[str(year) for year in compare.YEARS]].sum(axis=1) == N_DAYS).all()
    assert (totals["repositories"] == len(rows)).all()


@pytest.mark.unit
def test_importance_is_highest_for_the_only_informative_predictor(rows):
    drops = explain.importance_by_fold(rows, "logistic_regression", {}, n_shuffles=2, n_workers=1)

    assert drops.groupby("predictor")["drop_in_macro_f1"].mean().idxmax() == "size_kb"
    assert len(drops) == 15 * len(PREDICTORS)


@pytest.mark.unit
def test_evaluation_tables_count_every_error(rows, predictions):
    keep = (
        (predictions["model"] == "logistic_regression")
        & (predictions["validation"] == modelling.GROUPED)
        & (predictions["predictors"] == compare.ALL)
    )
    held_out = evaluation.join_rows(
        predictions.loc[keep, ["seed", "fold", "row", "predicted", "p_high"]],
        rows.set_index("row"),
    )

    years = evaluation.by_year(held_out)
    both = evaluation.with_and_without_empty_like(held_out)
    kinds = evaluation.high_band_errors(held_out)

    assert years["repositories"].sum() == len(rows)
    assert both["repositories"].tolist() == [len(rows), (~rows["is_empty_like"]).sum()]
    assert kinds["repositories"].iloc[:2].sum() == pytest.approx((rows[TARGET] == "high").sum())


@pytest.mark.unit
def test_errors_near_a_limit_are_recognised():
    predictions = pd.DataFrame(
        {
            TARGET: ["low", "low", "medium", "high"],
            "predicted": ["medium", "medium", "medium", "medium"],
            "stars": [60, 11, 300, 1_500],
        }
    )

    table = evaluation.near_limits(predictions)

    assert table.loc["low predicted as medium", "errors"] == 2
    assert table.loc["low predicted as medium", "errors_near_limit_percent"] == 50
    assert table.loc["high predicted as medium", "errors_near_limit_percent"] == 100


@pytest.mark.unit
def test_final_model_is_fitted_on_training_days_and_labels_every_test_row(rows):
    is_test = rows["created_day"] >= "2023"
    choice = {"model": "logistic_regression", "params": {"alpha": 1}}

    result = final_test.predict_test(choice, rows[~is_test], rows[is_test])

    assert result["row"].tolist() == rows.loc[is_test, "row"].tolist()
    assert (result["predicted"] == rows.loc[is_test, TARGET]).mean() > 0.9


@pytest.mark.unit
def test_shared_day_stops_the_final_test(rows):
    with pytest.raises(final_test.TestNotAllowedError, match="both sides"):
        final_test.predict_test({"model": "most_frequent", "params": {}}, rows, rows.tail(5))


@pytest.mark.unit
def test_changed_pipeline_stops_the_final_test():
    now = fingerprint()
    final_test.require_same_pipeline(now, now)

    with pytest.raises(final_test.TestNotAllowedError, match=r"modelling\.py"):
        final_test.require_same_pipeline({**now, "modelling.py": "other"}, now)


@pytest.mark.unit
def test_incomplete_test_predictions_are_refused():
    table = pd.DataFrame({"split": ["train", "test", "test"]})
    evaluation.require_whole_test_set(pd.DataFrame({"row": [2, 1]}), table)

    with pytest.raises(ValueError, match="exactly once"):
        evaluation.require_whole_test_set(pd.DataFrame({"row": [1]}), table)


@pytest.mark.unit
def test_second_run_of_the_test_is_refused(tmp_path):
    stored = tmp_path / "test_predictions.csv"
    final_test.require_first_run(stored)
    stored.touch()

    with pytest.raises(final_test.TestNotAllowedError, match="already run"):
        final_test.require_first_run(stored)


@pytest.mark.integration
def test_uncommitted_choice_is_refused(tmp_path):
    def git(*arguments: str) -> None:
        identity = ["-c", "user.name=Test", "-c", "user.email=test@example.com"]
        subprocess.run(["git", *identity, *arguments], cwd=tmp_path, check=True)

    choice = tmp_path / "reports" / "model" / "selected_model.json"
    choice.parent.mkdir(parents=True)
    choice.write_text("{}", encoding="utf-8")
    git("init", "-q")

    with pytest.raises(final_test.TestNotAllowedError, match="Commit the choice"):
        final_test.require_committed(tmp_path)
    git("add", ".")
    git("commit", "-q", "-m", "choice")
    assert len(final_test.require_committed(tmp_path)) == 40
    choice.write_text('{"changed": true}', encoding="utf-8")
    with pytest.raises(final_test.TestNotAllowedError, match="Commit the choice"):
        final_test.require_committed(tmp_path)
