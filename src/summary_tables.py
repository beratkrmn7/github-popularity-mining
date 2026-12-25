"""Summarise stored results into the tables that the report and the slides quote.

Nothing is fitted here except the two components of the cluster figure. Run from the project root:

    python -m src.summary_tables
"""

from __future__ import annotations

import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from src import clustering, config
from src.cleaning_log import LONG_DESCRIPTION
from src.modelling import BALANCED, GROUPED, PLAIN
from src.prepare import CLEAN_TABLE
from src.scoring import HIGH, score_predictions
from src.split import BANDS, TEST, TRAIN

FACTS = config.TABLES_DIR / "report_facts.csv"
RAW = "data/raw/repositories_raw.csv"
CLEAN = "data/processed/repositories_clean.csv"
VARIANTS = {
    (GROUPED, "all"): "",
    (BALANCED, "all"): "/balanced",
    (PLAIN, "all"): "/plain",
    (GROUPED, "without days_since_push"): "/without_push",
}
RECENT_DAYS = 90
Fact = tuple[float, str]


def main() -> None:
    table = pd.read_csv(CLEAN_TABLE, keep_default_na=False)
    folds = _stored("cv_fold_scores")
    _write(cv_summary(folds), "cv_summary")
    _write(importance_summary(_stored("permutation_importance")), "permutation_importance_summary")
    _write(medians_by_band(table), "medians_by_band_training_days")
    facts = {
        **collection_facts(),
        **sample_facts(table),
        **owner_facts(),
        **clustering_facts(),
        **classification_facts(table, folds),
        **anomaly_facts(),
    }
    listed = pd.DataFrame(facts, index=["value", "computed_from"]).T.rename_axis("fact")
    listed.to_csv(FACTS, lineterminator="\n")
    print(f"{len(listed)} facts written to {FACTS.name}")


def cv_summary(folds: pd.DataFrame) -> pd.DataFrame:
    """Mean and sample standard deviation of every score over the folds of each run."""
    variants = [
        VARIANTS[pair] for pair in zip(folds["validation"], folds["predictors"], strict=True)
    ]
    runs = folds["model"] + pd.Series(variants, folds.index)
    scores = folds.drop(columns=["model", "validation", "predictors", "seed", "fold"])
    grouped = scores.groupby(runs.rename("run"), sort=False)
    parts = [grouped.mean().add_suffix("_mean"), grouped.std(ddof=1).add_suffix("_sd")]
    return pd.concat([grouped.size().rename("folds"), *parts], axis=1)


def importance_summary(drops: pd.DataFrame) -> pd.DataFrame:
    """Drop in macro F1 for every shuffled predictor over the 15 folds."""
    grouped = drops.groupby("predictor")["drop_in_macro_f1"]
    return grouped.agg(["mean", "std", "min", "max"]).sort_values("mean", ascending=False)


def medians_by_band(table: pd.DataFrame) -> pd.DataFrame:
    """Medians of the numeric predictors in each band on the training days."""
    train = table[table["split"] == TRAIN]
    names = ["age_days", "days_since_push", "size_kb", "n_topics", "description_length"]
    return train.groupby("popularity_band")[names].median().loc[list(BANDS)]


# --- Single numbers: name -> (value, source) -------------------------------------------------


def collection_facts() -> dict[str, Fact]:
    source = "data/raw/request_log.csv"
    log = pd.read_csv(config.RAW_DIR / "request_log.csv")
    raw = pd.read_csv(config.RAW_DIR / "repositories_raw.csv", keep_default_na=False)
    per_day = pd.to_datetime(raw["created_at"], utc=True).dt.date.value_counts()
    return {
        "requests": (len(log), source),
        "requests_failed": (int((log["outcome"] != "ok").sum()), source),
        "rows_raw": (len(raw), RAW),
        "raw_duplicates": (int(raw["repo_id"].duplicated().sum()), RAW),
        "raw_below_10_stars": (int((raw["stars"] < config.MIN_STARS).sum()), RAW),
        "empty_language_percent": ((raw["language"] == "").mean() * 100, RAW),
        "empty_license_percent": ((raw["license_spdx"] == "").mean() * 100, RAW),
        "largest_day": (int(per_day.max()), RAW),
        "smallest_day": (int(per_day.min()), RAW),
        "stars_of_removed_row": (int(raw["stars"].min()), RAW),
    }


def sample_facts(table: pd.DataFrame) -> dict[str, Fact]:
    train, test = table[table["split"] == TRAIN], table[table["split"] == TEST]
    facts = {
        "rows": len(table),
        "days": table["created_day"].nunique(),
        "days_2025": table.loc[table["created_day"] >= "2025", "created_day"].nunique(),
        "days_2025_test": test.loc[test["created_day"] >= "2025", "created_day"].nunique(),
        "rows_per_day": len(table) / table["created_day"].nunique(),
        "rows_train": len(train),
        "rows_test": len(test),
        "days_train": train["created_day"].nunique(),
        "days_test": test["created_day"].nunique(),
        "pushed_before_created": int(table["pushed_before_created"].sum()),
        "empty_like": int(table["is_empty_like"].sum()),
        "empty_like_train": int(train["is_empty_like"].sum()),
        "empty_like_test": int(test["is_empty_like"].sum()),
        "long_descriptions": int((table["description_length"] > LONG_DESCRIPTION).sum()),
        "longest_description": int(table["description_length"].max()),
        "python_percent": (table["language"] == "Python").mean() * 100,
        "low_per_high": (table["popularity_band"] == "low").sum()
        / (table["popularity_band"] == HIGH).sum(),
        "organization_percent": (table["owner_type"] == "Organization").mean() * 100,
        "no_topics_train_percent": (train["n_topics"] == 0).mean() * 100,
        "no_description_train_percent": (train["description_length"] == 0).mean() * 100,
    }
    for side, rows in (("", table), ("_train", train), ("_test", test)):
        for band in BANDS:
            in_band = rows["popularity_band"] == band
            facts[f"{band}{side}"] = int(in_band.sum())
            facts[f"{band}{side}_percent"] = in_band.mean() * 100
    recent = train["days_since_push"] <= RECENT_DAYS
    for band in ("low", "high"):
        facts[f"pushed_recently_{band}_percent"] = (
            recent[train["popularity_band"] == band].mean() * 100
        )
    return {name: (value, CLEAN) for name, value in facts.items()}


def owner_facts() -> dict[str, Fact]:
    """The comparison of owners in percent and percentage points."""
    source = "owner_type_comparison.csv"
    shares = _stored("owner_type_comparison").set_index("Unnamed: 0")["all repositories"] * 100
    return {
        "owner_high_organization_percent": (shares["high_share_organization"], source),
        "owner_high_user_percent": (shares["high_share_user"], source),
        "owner_difference_points": (shares["difference"], source),
        "owner_difference_points_low": (shares["difference_low"], source),
        "owner_difference_points_high": (shares["difference_high"], source),
    }


def clustering_facts() -> dict[str, Fact]:
    values = clustering.feature_matrix(clustering.load_rows())
    explained = PCA(2).fit(StandardScaler().fit_transform(values)).explained_variance_ratio_ * 100
    two_level = _stored("clustering_k_with_two_level_columns")
    ward = _stored("clustering_k").set_index("k")["ward_silhouette"]
    return {
        "pca_first_percent": (explained[0], CLEAN),
        "pca_second_percent": (explained[1], CLEAN),
        "pca_both_percent": (explained.sum(), CLEAN),
        "two_level_best_silhouette": (
            two_level["silhouette"].max(),
            "clustering_k_with_two_level_columns.csv",
        ),
        "ward_best_k": (int(ward.idxmax()), "clustering_k.csv"),
    }


def classification_facts(table: pd.DataFrame, folds: pd.DataFrame) -> dict[str, Fact]:
    main = folds[(folds["validation"] == GROUPED) & (folds["predictors"] == "all")]
    by_fold = main.pivot(index=["seed", "fold"], columns="model", values="macro_f1")
    gap = by_fold["random_forest"] - by_fold["gradient_boosting"]
    test = table.loc[table["split"] == TEST, ["popularity_band"]]
    always_low = score_predictions(test.assign(predicted="low", p_high=0.0))
    errors = _stored("test_high_band_errors").set_index("Unnamed: 0")["repositories"]
    flagged_wrongly = errors["false positive (not high, flagged)"]
    scores = _stored("test_scores").set_index("Unnamed: 0")["value"]
    counts = _stored("cv_confusions")
    linear = counts[counts["model"] == "logistic_regression"].set_index("actual")["high"]
    grouped = _stored("cv_folds").query("validation == @GROUPED")
    share = test["popularity_band"].eq(HIGH).mean()
    return {
        "forest_ahead_mean": (gap.mean(), "cv_fold_scores.csv"),
        "forest_ahead_sd": (gap.std(ddof=1), "cv_fold_scores.csv"),
        "forest_ahead_folds": (int((gap > 0).sum()), "cv_fold_scores.csv"),
        "folds": (len(gap), "cv_fold_scores.csv"),
        "fold_high_percent_min": (grouped["high_percent"].min(), "cv_folds.csv"),
        "fold_high_percent_max": (grouped["high_percent"].max(), "cv_folds.csv"),
        "settings_tried": (len(_stored("search_results")), "search_results.csv"),
        "always_low_accuracy": (always_low["accuracy"], CLEAN),
        "always_low_macro_f1": (always_low["macro_f1"], CLEAN),
        "test_wrong_per_correct": (
            flagged_wrongly / errors["true positive (high, found)"],
            "test_high_band_errors.csv",
        ),
        "test_ap_over_share": (scores["ap_high"] / share, "test_scores.csv"),
        "linear_wrong_per_correct": (
            (linear["low"] + linear["medium"]) / linear["high"],
            "cv_confusions.csv",
        ),
    }


def anomaly_facts() -> dict[str, Fact]:
    changes = _stored("anomaly_sensitivity")
    seeds = changes.query("method == 'isolation_forest' and threshold_percent == 1")["jaccard"]
    neighbours = changes.query("method == 'lof' and threshold_percent == 1")
    agreed = _stored("anomaly_agreement").set_index("threshold_percent").loc[1.0]
    sizes = _stored("anomaly_check_by_change").query("method == 'lof'")
    grown = _stored("anomaly_check_by_change").query(
        "size == 'above 10' and direction == 'more stars'"
    )
    small = sizes.loc[sizes["size"] == "below 3", "changed_rows"].sum()
    return {
        "forest_seed_jaccard_min": (seeds.min(), "anomaly_sensitivity.csv"),
        "forest_seed_jaccard_max": (seeds.max(), "anomaly_sensitivity.csv"),
        **{
            f"lof_jaccard_{change.replace(' ', '_')}": (jaccard, "anomaly_sensitivity.csv")
            for change, jaccard in zip(neighbours["change"], neighbours["jaccard"], strict=True)
        },
        "agreement_over_chance": (
            agreed["jaccard"] / agreed["jaccard_by_chance"],
            "anomaly_agreement.csv",
        ),
        **{
            f"large_increase_found_{method}": (percent, "anomaly_check_by_change.csv")
            for method, percent in zip(grown["method"], grown["flagged_percent"], strict=True)
        },
        "small_exchanges_percent": (
            small / sizes["changed_rows"].sum() * 100,
            "anomaly_check_by_change.csv",
        ),
    }


# --- Helpers ---------------------------------------------------------------------------------


def _stored(name: str) -> pd.DataFrame:
    return pd.read_csv(config.TABLES_DIR / f"{name}.csv")


def _write(table: pd.DataFrame, name: str) -> None:
    table.to_csv(config.TABLES_DIR / f"{name}.csv", lineterminator="\n")


if __name__ == "__main__":
    main()
