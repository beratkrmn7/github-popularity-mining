"""The report may only contain numbers that agree with the stored tables."""

import json
from collections import Counter

import pandas as pd
import pytest

from src import build_report, check_report, config, quotes, report_tables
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


def test_check_notices_a_wrong_quote_and_a_wrong_cell(generated: dict) -> None:
    quoted = check_report.check_quotes({"facts:rows|,.0f": "37,794"})
    tables = {"test_result": [["Macro F1", "0.521"]]}

    assert quoted[0]["agrees"] == "no"
    assert check_report.check_tables(tables) == ["table test_result: 0.521 is not stored"]


def test_check_notices_a_new_typed_number_and_an_unused_entry() -> None:
    problems = check_report.check_typed(Counter({"42": 2, "0.9": 1}), {"42": 1, "60": 1})

    assert len(problems) == 3


def test_rounding_is_judged_at_the_precision_of_the_cell() -> None:
    assert check_report.rounds_to(0.4214, "0.421")
    assert not check_report.rounds_to(0.4216, "0.421")
    assert check_report.rounds_to(-0.047, "\u22120.05")
    assert check_report.rounds_to(5.1263e11, "5.13e11")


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


def test_every_table_cell_is_stored_and_up_to_date(generated: dict) -> None:
    assert generated["tables"] == report_tables.build_all()
    assert check_report.check_tables(generated["tables"]) == []


def test_typed_numbers_are_on_the_reviewed_list() -> None:
    typed = check_report.numbers(check_report.typed_text())

    assert (
        check_report.check_typed(typed, check_report.read_fixed(check_report.FIXED_NUMBERS)) == []
    )


def test_pdf_has_no_other_number_and_the_right_length(source: str, generated: dict) -> None:
    fixed = check_report.read_fixed(check_report.FIXED_NUMBERS)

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
    assert 5.5 < stars["mean"] / stars["median"] < 6
    assert _table("outliers").loc["stars", "upper_fence"] < 1000
    assert float(owners["p_value"]) < 0.001


def test_statement_that_organizations_are_ahead_for_every_number_of_stars() -> None:
    table = pd.read_csv(config.PROCESSED_DIR / "repositories_clean.csv")
    limits = sorted(table["stars"].unique())[1:]
    shares = {
        owner: [(rows["stars"] >= limit).mean() for limit in limits]
        for owner, rows in table.groupby("owner_type")
    }

    assert all(
        organization > user
        for organization, user in zip(shares["Organization"], shares["User"], strict=True)
    )


def test_statements_about_clusters() -> None:
    table = _table("clustering_k")

    assert table["silhouette"].idxmax() == 4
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
    importance = _table("permutation_importance_summary")["mean"]
    assert importance.index[0] == "days_since_push"
    assert importance.iloc[0] > 2 * importance.iloc[1]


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

    assert summary["largest_group_of_identical_rows"] < 100
    assert check["isolation_forest"] < 1 < check["lof"]
    assert len(lof.drop_duplicates(["stars", "forks", "open_issues"])) == 3
    assert lof["forks"].max() <= 1
