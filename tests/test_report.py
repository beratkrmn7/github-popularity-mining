"""The report may only contain numbers that agree with the stored tables."""

import json
from collections import Counter
from collections.abc import Callable

import pandas as pd
import pytest

from src import build_report, check_report, check_tables, config, quotes, report_tables
from src.modelling import MODELS


@pytest.fixture(scope="module")
def source() -> str:
    return build_report.SOURCE.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def generated() -> dict:
    return json.loads(build_report.GENERATED.read_text(encoding="utf-8"))


# --- Looking up numbers ----------------------------------------------------------------------


def test_references_are_found_in_all_three_forms() -> None:
    text = '#num("facts:rows") and #pct("facts:high_percent"), #val("a:b:c", ".3f")'

    found = build_report.references(text)

    assert sorted(found) == [
        ("a:b:c", ".3f"),
        ("facts:high_percent", ".1f"),
        ("facts:rows", ",.0f"),
    ]


def test_lookup_reads_facts_tables_and_json_files() -> None:
    summary = json.loads((config.TABLES_DIR / "anomaly_summary.json").read_text(encoding="utf-8"))

    assert quotes.render("facts:rows", ",.0f") == "37,793"
    assert quotes.lookup("anomaly_summary.json:flagged.lof") == summary["flagged"]["lof"]
    assert quotes.render("spearman_training_days:days_since_push:stars", ".2f").startswith("\u2212")
    with pytest.raises(KeyError):
        quotes.lookup("facts:does_not_exist")


# --- The checks notice mistakes --------------------------------------------------------------


def test_check_notices_a_wrong_quote() -> None:
    quoted = check_report.check_quotes({"facts:rows|,.0f": "37,794"})

    assert quoted[0]["agrees"] == "no"


def _changed(tables: dict, name: str, change: Callable[[list], list]) -> dict:
    return {**tables, name: change([list(row) for row in tables[name]])}


@pytest.mark.parametrize("name", sorted(check_tables.RULES))
def test_check_notices_a_wrong_table(name: str, source: str, generated: dict) -> None:
    changes: dict[str, Callable[[list], list]] = {
        "last cell": lambda rows: [*rows[:-1], [*rows[-1][:-1], "0.987"]],
        "two rows swapped": lambda rows: [rows[-1], *rows[1:-1], rows[0]],
        "row missing": lambda rows: rows[:-1],
        "two columns swapped": lambda rows: [[*row[:-2], row[-1], row[-2]] for row in rows],
    }

    for label, change in changes.items():
        tables = _changed(generated["tables"], name, change)
        assert check_tables.check_tables(tables, source), label


def test_check_notices_swapped_headers(source: str, generated: dict) -> None:
    swapped = source.replace('"Isolation Forest", "LOF"),', '"LOF", "Isolation Forest"),')

    assert swapped != source
    assert check_tables.check_tables(generated["tables"], swapped) == [
        "table anomaly_methods: the headers differ from the rule"
    ]


def test_check_notices_a_new_typed_number_and_an_unused_entry() -> None:
    problems = check_report.check_typed(Counter({"42": 2, "0.9": 1}), {"42": 1, "60": 1})

    assert len(problems) == 3


def test_rounding_is_judged_at_the_precision_of_the_cell() -> None:
    assert check_tables.rounds_to(0.4214, "0.421")
    assert not check_tables.rounds_to(0.4216, "0.421")
    assert check_tables.rounds_to(-0.047, "\u22120.05")
    assert check_tables.rounds_to(5.1263e11, "5.13e11")


@pytest.mark.parametrize(
    ("value", "shown"),
    [
        (7.5613e-07, f"7.6{report_tables.TIMES}10⁻⁷"),
        (9.96e-05, f"1.0{report_tables.TIMES}10⁻⁴"),
        (1e-16, "< 10⁻¹⁵"),
        (0.0421, "0.042"),
        (1.0, "1.000"),
        (float("nan"), report_tables.NONE),
    ],
)
def test_p_values_are_shown_with_a_readable_size(value: float, shown: str) -> None:
    assert report_tables.p_value(value) == shown


def test_check_notices_a_figure_that_is_never_mentioned() -> None:
    assert check_report.check_labels("#image() <fig-a> and @fig-b <fig-b>") == [
        "fig-a is never mentioned"
    ]


# --- The finished report ---------------------------------------------------------------------


def test_every_quoted_number_agrees_with_its_table(source: str, generated: dict) -> None:
    rows = check_report.check_quotes(generated["values"])

    assert {f"{ref}|{spec}" for ref, spec in build_report.references(source)} == set(
        generated["values"]
    )
    assert all(row["agrees"] == "yes" for row in rows)


def test_every_table_cell_is_right_and_up_to_date(source: str, generated: dict) -> None:
    assert generated["tables"] == report_tables.build_all()
    assert check_tables.check_tables(generated["tables"], source) == []


def test_typed_numbers_are_on_the_reviewed_list() -> None:
    typed = check_report.numbers(check_report.typed_text())

    assert (
        check_report.check_typed(typed, check_report.read_fixed(check_report.FIXED_NUMBERS)) == []
    )


@pytest.mark.skipif(not build_report.PDF.exists(), reason="run python -m src.build_report first")
def test_pdf_has_no_other_number_and_the_right_length(source: str, generated: dict) -> None:
    fixed = check_report.with_cover(check_report.read_fixed(check_report.FIXED_NUMBERS))

    assert check_report.check_pdf(build_report.PDF, generated, fixed) == []
    assert check_report.check_labels(source) == []
    assert "size: 11pt" in source


# --- Statements made in words ----------------------------------------------------------------


def _table(name: str) -> pd.DataFrame:
    return pd.read_csv(config.TABLES_DIR / f"{name}.csv", index_col=0)


def test_statements_about_the_data() -> None:
    facts = _table("report_facts")["value"].astype(float)
    raw = pd.read_csv(config.RAW_DIR / "repositories_raw.csv", keep_default_na=False)
    empty = [name for name in raw if (raw[name].astype(str) == "").any()]
    stars = _table("descriptives_all").loc["stars"]
    owners = _table("owner_type_comparison")["all repositories"]

    assert facts["raw_duplicates"] == 0
    assert facts["raw_below_10_stars"] == 1
    assert sorted(empty) == ["language", "license_spdx"]
    assert facts["empty_license_percent"] > 40
    assert facts["extreme_descriptions"] == 2
    assert 5.5 < stars["mean"] / stars["median"] < 6
    assert _table("outliers").loc["stars", "upper_fence"] < 1000
    assert float(owners["p_value"]) < 0.001


def test_statement_about_last_pushes_of_older_repositories() -> None:
    table = pd.read_csv(config.PROCESSED_DIR / "repositories_clean.csv")
    pushes = table.loc[table["age_days"] > 1500, "days_since_push"]
    days = pd.Timestamp("2026-12-24") - pd.to_timedelta(pushes, unit="D")
    months = days.dt.strftime("%Y-%m").value_counts()

    # More than in every other month from 2022 to 2025, and the peak in December is on the 8th
    others = months[(months.index >= "2022-01") & (months.index < "2026-01")]
    assert set(others.index[:2]) == {"2022-12", "2023-01"}
    assert days[days.dt.strftime("%Y-%m") == "2022-12"].mode().item() == pd.Timestamp("2022-12-08")


def test_statement_that_organizations_are_ahead_for_every_number_of_stars() -> None:
    table = pd.read_csv(config.PROCESSED_DIR / "repositories_clean.csv")
    limits = sorted(table["stars"].unique())
    shares = pd.DataFrame(
        {
            owner: [(rows["stars"] >= limit).mean() for limit in limits]
            for owner, rows in table.groupby("owner_type")
        },
        index=limits,
    )
    above = shares.iloc[1:]

    # Both groups start at 100%, because 10 stars define the population
    assert limits[0] == config.MIN_STARS
    assert shares.iloc[0].eq(1).all()
    assert (above["Organization"] > above["User"]).all()
    # "The ratio does not rise at every step"
    ratio = above["Organization"] / above["User"]
    assert ratio[ratio.index >= 1000].iloc[0] > ratio[ratio.index >= 100].iloc[0]
    assert (ratio.diff().dropna() < 0).any()


def test_statements_about_pushes_before_the_creation() -> None:
    table = pd.read_csv(config.PROCESSED_DIR / "repositories_clean.csv")
    above_diagonal = table["days_since_push"] > table["age_days"]

    # An earlier calendar day implies an earlier time, but not the other way round
    assert table.loc[above_diagonal, "pushed_before_created"].all()
    assert above_diagonal.sum() < table["pushed_before_created"].sum()


def test_statements_about_the_descriptive_statistics() -> None:
    table = _table("descriptives_all")

    assert 5.5 < table.loc["stars", "mean"] / table.loc["stars", "median"] < 6
    assert abs(table.loc["age_days", "mean"] / table.loc["age_days", "median"] - 1) < 0.02
    assert abs(table.loc["age_days", "skewness"]) < 0.1
    assert (table.loc[["n_topics", "forks", "open_issues"], "mode"] == 0).all()
    clean = pd.read_csv(config.PROCESSED_DIR / "repositories_clean.csv")
    assert clean["age_days"].nunique() == clean["created_day"].nunique()


@pytest.mark.parametrize("rows", ["all repositories", "without empty-like", "training days only"])
def test_statements_about_the_owner_comparison(rows: str) -> None:
    result = _table("owner_type_comparison")[rows].astype(float)

    # "The interval over days excludes 0" and "more than twice as large"
    assert result["rank_biserial_low"] > 0
    assert result["difference_low"] > 0
    assert result["high_share_organization"] > 2 * result["high_share_user"]
    # "there was no tie", and both sign tests point in the same direction at the 5% level
    assert result[["days_tied", "days_unpaired", "rank_days_tied"]].eq(0).all()
    assert result["days_organization_higher"] > result["days_user_higher"]
    assert result["rank_days_organization_higher"] > result["rank_days_user_higher"]
    assert result[["sign_test_p", "rank_sign_test_p"]].lt(0.05).all()


def test_statement_that_every_fold_gives_the_same_transformations() -> None:
    folds = _table("log_rule_by_fold")

    assert len(folds) == 35
    assert folds["same_decision"].all()
    assert folds["same_data"].all()


def test_statements_about_clusters() -> None:
    table = _table("clustering_k")

    assert table["silhouette"].idxmax() == 4
    assert 0.01 < table.loc[4, "silhouette"] - table.loc[3, "silhouette"] < 0.012
    assert table["bootstrap_ari_median"].idxmax() == 4
    assert table["seed_ari_min"].max() < 0.6
    sensitivity = _table("clustering_sensitivity")["ari_with_main_result"]
    left_out = sensitivity[sensitivity.index.str.contains("_")]
    assert left_out.idxmin() == "without n_topics"


def test_statements_about_models() -> None:
    runs = _table("cv_summary")
    order = ["random_forest", "gradient_boosting", "logistic_regression"]
    for suffix in ("", "/balanced", "/plain", "/without_push"):
        scores = runs.loc[[f"{model}{suffix}" for model in order], "macro_f1_mean"]
        assert scores.is_monotonic_decreasing, suffix
    forest, linear = runs.loc["random_forest"], runs.loc["logistic_regression"]
    assert f"{forest['ap_high_mean']:.3f}" == f"{linear['ap_high_mean']:.3f}"
    # A small lead over boosting, and an average precision that is ahead in some folds only
    facts = _table("report_facts")["value"].astype(float)
    assert 0 < facts["forest_ahead_mean"] < facts["forest_ahead_sd"]
    assert facts["ap_gap_lowest"] < 0 < facts["ap_gap_highest"]
    assert linear["recall_high_mean"] > 2 * forest["recall_high_mean"]
    assert linear["precision_high_mean"] < forest["precision_high_mean"] / 2
    # Without the last push the logistic regression ranks the high band better
    without = runs["ap_high_mean"].filter(like="/without_push")
    assert without.idxmax() == "logistic_regression/without_push"
    # "All models need only seconds"
    assert _table("training_time")["max_s"].max() < 60
    importance = _table("permutation_importance_summary")["mean"]
    assert list(importance.index[:4]) == ["days_since_push", "size_kb", "age_days", "n_topics"]
    assert importance.iloc[0] > 2 * importance.iloc[1]


def test_statements_about_the_test_result() -> None:
    facts = _table("report_facts")["value"].astype(float)
    test, trivial = _table("test_scores")["value"], _table("test_scores_always_low")["value"]
    cross_validation = _table("cv_summary").loc["random_forest"]
    by_year = _table("cv_by_year")["macro_f1"]

    assert test["macro_f1"] > trivial["macro_f1"]
    assert test["accuracy"] < trivial["accuracy"]
    assert test["weighted_f1"] < trivial["weighted_f1"]
    assert (by_year.idxmin(), by_year.idxmax()) == (2025, 2019)
    # The overall scores agree, but the earlier recall of the high band is above the interval
    intervals = _table("test_scores")
    for score in ("macro_f1", "accuracy", "weighted_f1", "ap_high"):
        low, high = intervals.loc[score, ["low", "high"]]
        assert low < cross_validation[f"{score}_mean"] < high, score
    recall = cross_validation["recall_high_mean"]
    assert (
        intervals.loc["recall_high", "high"] < recall < intervals.loc["recall_high", "high"] + 0.01
    )
    # "Most of the others are called low" (medium band)
    medium = _table("test_confusion").loc["medium"]
    assert medium["low"] > medium["high"]
    # The years "may contribute": both ways to weight them lower the score
    for name in ("year_mix_macro_f1", "year_mix_pooled_macro_f1"):
        assert facts[f"{name}_test"] < facts[f"{name}_train"]


def test_best_settings_lie_at_the_edge_as_reported() -> None:
    results = _table("search_results").reset_index()
    best = results[results["rank"] == 1].drop_duplicates("model").set_index("model")["settings"]
    forest = json.loads(best["random_forest"])
    boosting = json.loads(best["gradient_boosting"])
    numeric = ("learning_rate", "max_iter", "max_leaf_nodes")

    assert MODELS["random_forest"].grid["max_features"] == ("sqrt", 0.3)
    assert forest["max_features"] == 0.3
    assert all(boosting[name] == max(MODELS["gradient_boosting"].grid[name]) for name in numeric)
    assert all(json.loads(settings)["class_weight"] == "balanced" for settings in best)


def test_statements_about_anomalies() -> None:
    summary = json.loads((config.TABLES_DIR / "anomaly_summary.json").read_text(encoding="utf-8"))
    examples = pd.read_csv(config.TABLES_DIR / "anomaly_examples.csv")
    lof = examples[examples["method"] == "lof"]
    check = _table("anomaly_check")["flagged_percent"]

    checked = _table("anomaly_check")
    assert (checked["selected_rows"] - checked["unchanged_draws"]).equals(checked["changed_rows"])
    forest = checked.loc["isolation_forest"]
    assert f"{forest['flagged_percent']:.1f}" == f"{forest['selected_flagged_percent']:.1f}"
    assert summary["largest_group_of_identical_rows"] < 100
    assert check["isolation_forest"] < 1 < check["lof"] < 50
    assert len(lof.drop_duplicates(["stars", "forks", "open_issues"])) == 3
    assert lof["forks"].max() <= 1
    # "Most of them therefore received no anomaly flag"
    facts = _table("report_facts")["value"].astype(float)
    empty_like = facts["empty_like"]
    assert all(flagged < empty_like / 2 for flagged in summary["empty_like_flagged"].values())
    # "This bar is therefore no successful detection"
    before, after = (
        facts[f"large_decrease_{when}_isolation_forest"] for when in ("before", "found")
    )
    assert before > after
