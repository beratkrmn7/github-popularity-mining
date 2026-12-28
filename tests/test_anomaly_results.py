"""Checks that the stored anomaly tables follow the rules and match the data."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from src import anomaly, config, run_anomaly

pytestmark = pytest.mark.integration

# On Linux, LOF scores of some rows differ slightly from the stored ones, which were computed on
# Windows. The order of equally distant neighbours is the likely reason.
SCORE_TOLERANCES = {"isolation_forest": 1e-6, "lof": 0.02}


@pytest.fixture(scope="module")
def rows() -> pd.DataFrame:
    loaded = anomaly.load_rows()
    return loaded.assign(extreme_in_one_value=anomaly.extreme_in_one_value(loaded))


@pytest.fixture(scope="module")
def scores() -> pd.DataFrame:
    return pd.read_csv(run_anomaly.SCORES, index_col="row")


@pytest.fixture(scope="module")
def flags(scores) -> dict[str, np.ndarray]:
    return {name: anomaly.flag(scores[name]) for name in scores}


@pytest.fixture(scope="module")
def summary() -> dict:
    return json.loads(run_anomaly.SUMMARY.read_text(encoding="utf-8"))


def stored(name: str, **options) -> pd.DataFrame:
    return pd.read_csv(config.TABLES_DIR / f"{name}.csv", **options)


@pytest.fixture(scope="module")
def fresh_scores(rows) -> dict[str, np.ndarray]:
    values = anomaly.feature_matrix(rows)
    return {name: method(values) for name, method in anomaly.METHODS.items()}


@pytest.mark.parametrize("method", list(anomaly.METHODS))
def test_stored_scores_match_a_new_run(scores, fresh_scores, method):
    expected = pytest.approx(fresh_scores[method], abs=SCORE_TOLERANCES[method])

    assert scores[method].to_numpy() == expected


@pytest.mark.parametrize("method", list(anomaly.METHODS))
def test_a_new_run_flags_exactly_the_stored_repositories(flags, fresh_scores, method):
    fresh = anomaly.flag(fresh_scores[method])

    assert np.flatnonzero(fresh).tolist() == np.flatnonzero(flags[method]).tolist()


def test_number_of_neighbours_is_larger_than_any_group_of_identical_rows(summary):
    smallest = min(anomaly.N_NEIGHBORS, *run_anomaly.OTHER_NEIGHBORS)

    assert summary["largest_group_of_identical_rows"] < smallest


def test_stored_agreement_matches_the_scores(scores):
    expected = run_anomaly.agreement({name: scores[name].to_numpy() for name in scores})

    table = stored("anomaly_agreement", index_col="threshold_percent")

    pd.testing.assert_frame_equal(table, expected, check_dtype=False)


def test_every_planned_change_is_in_the_sensitivity_table():
    table = stored("anomaly_sensitivity")

    counts = table.groupby(["method", "threshold_percent"])["change"].nunique()

    assert counts["isolation_forest"].tolist() == [10, 10, 10]
    assert counts["lof"].tolist() == [2, 2, 2]


def test_stored_groups_and_patterns_match_the_flags(rows, flags, summary):
    groups = stored("anomaly_groups", index_col="measure")
    patterns = stored("anomaly_patterns", index_col="pattern")

    for name, mask in flags.items():
        expected = anomaly.describe_group(rows[mask])
        assert groups[f"all {name}"].to_dict() == pytest.approx(expected)
        shares = anomaly.patterns(rows)[mask].mean() * 100
        assert patterns.loc[shares.index, name].to_dict() == pytest.approx(shares.to_dict())
        assert summary["empty_like_flagged"][name] == rows.loc[mask, "is_empty_like"].sum()


def test_check_covers_every_seed_and_repeats_for_one_of_them(rows, flags):
    table = stored("anomaly_check", index_col="method")
    by_change = stored("anomaly_check_by_change").groupby("method")

    assert (by_change["changed_rows"].sum() == table["changed_rows"]).all()
    assert (by_change["flagged"].sum() == table["flagged"]).all()
    once = run_anomaly.check_once(rows[list(anomaly.FEATURES)], flags, seed=1)
    share = run_anomaly.summarise_check(once)["flagged_percent"]
    gap = (share - table["flagged_percent"]).abs()
    assert (gap < 4 * table["flagged_percent_sd"]).all()


def test_selected_changed_and_identical_rows_are_counted_from_the_data(rows):
    table = stored("anomaly_check", index_col="method")
    categories = stored("anomaly_check_categories", index_col="category")
    n_seeds = len(run_anomaly.CHECK_SEEDS)
    counted = pd.Series(0, index=list(anomaly.CATEGORIES))
    for seed in run_anomaly.CHECK_SEEDS:
        exchanged, selected = anomaly.exchange_stars(rows, seed)
        names = anomaly.category_of(rows["stars"], exchanged["stars"], selected)
        counted += pd.Series(names).value_counts().reindex(counted.index, fill_value=0)

    assert categories["rows"].to_dict() == counted.to_dict()
    assert counted.sum() == n_seeds * len(rows)
    assert (table["changed_rows"] == counted[anomaly.CHANGED]).all()
    assert (table["unchanged_draws"] == counted[anomaly.IDENTICAL]).all()
    assert (table["selected_rows"] == round(anomaly.SHARE * len(rows)) * n_seeds).all()


@pytest.mark.parametrize("method", list(anomaly.METHODS))
def test_flags_of_the_check_add_up(rows, method):
    table = stored("anomaly_check", index_col="method").loc[method]
    flagged = stored("anomaly_check_categories", index_col="category")[f"{method}_flagged"]
    per_seed = round(anomaly.SHARE * len(rows))

    assert flagged[anomaly.CHANGED] == table["flagged"]
    assert flagged[[anomaly.CHANGED, anomaly.IDENTICAL]].sum() == table["selected_flagged"]
    # A repetition can flag more than 1% if scores are tied at the limit
    assert 0 <= flagged.sum() - per_seed * len(run_anomaly.CHECK_SEEDS) < 5


def test_examples_hide_identity_and_exact_values():
    table = stored("anomaly_examples")

    assert set(table) == {"method", "chosen_as", *anomaly.EXAMPLE_COLUMNS}
    assert (table["stars"] == anomaly.round_to_two_digits(table["stars"])).all()
