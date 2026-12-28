"""Tables of the report as rows of formatted text, built from the stored tables."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping

import numpy as np
import pandas as pd

from src import config
from src.modelling import MODELS
from src.split import BANDS

Rows = list[list[str]]
MODEL_NAMES = {
    "most_frequent": "Always \u201clow\u201d",
    "stratified": "Random guess by share",
    "logistic_regression": "Logistic regression",
    "random_forest": "Random forest",
    "gradient_boosting": "Gradient boosting",
}
SCORE_NAMES = {
    "macro_f1": "Macro F1",
    "accuracy": "Accuracy",
    "weighted_f1": "Weighted F1",
    "f1_low": "F1, low",
    "f1_medium": "F1, medium",
    "f1_high": "F1, high",
    "precision_high": "Precision, high",
    "recall_high": "Recall, high",
    "ap_high": "Average precision, high",
}
METHODS = {"isolation_forest": "Isolation Forest", "lof": "LOF"}
NONE = "\u2013"  # shown where a value does not exist
SMALLEST_P = 1e-15
MINUS_POWER = "\N{SUPERSCRIPT MINUS}"
MINUS, TIMES = "\N{MINUS SIGN}", "\N{MULTIPLICATION SIGN}"
SUPERSCRIPT = str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")


def build_all() -> dict[str, Rows]:
    """Return every table by its name in report.typ."""
    makers: tuple[Callable[[], Rows], ...] = (
        descriptives,
        frequencies,
        normality,
        outliers,
        features,
        clusters,
        cluster_scores,
        cluster_sensitivity,
        owner_test,
        comparison,
        band_scores,
        variants,
        grids,
        years,
        test_result,
        high_errors,
        anomaly_methods,
        anomaly_agreement,
        anomaly_check,
        anomaly_examples,
    )
    return {make.__name__: make() for make in makers}


# --- Exploration -----------------------------------------------------------------------------


def descriptives() -> Rows:
    table = _stored("descriptives_all")
    names = {
        "mean": "Mean",
        "median": "Median",
        "mode": "Mode",
        "variance": "Variance",
        "sd": "Std. deviation",
        "min": "Minimum",
        "q1": "First quartile",
        "q3": "Third quartile",
        "max": "Maximum",
        "iqr": "IQR",
        "skewness": "Skewness",
        "excess_kurtosis": "Excess kurtosis",
        "cv_percent": "CV (%)",
    }
    return [[label, *(short(value) for value in table[name])] for name, label in names.items()]


def frequencies() -> Rows:
    table = pd.read_csv(config.TABLES_DIR / "frequencies.csv", names=["field", "level", "n", "p"],
                        header=0, keep_default_na=False)  # fmt: skip
    shown = table[table["field"].isin(["language", "license"])]
    return [[row.field, row.level, whole(row.n), f"{row.p:.1f}"] for row in shown.itertuples()]


def normality() -> Rows:
    table = _stored("normality")
    return [
        [
            name,
            number(row["skewness"], 2),
            number(row["excess kurtosis"], 2),
            whole(row.iloc[2]),
            "< 0.001" if row.iloc[3] < 0.001 else number(row.iloc[3], 3),
            f"{row.iloc[4]:.0f}",
        ]
        for name, row in table.iterrows()
    ]


def outliers() -> Rows:
    table = _stored("outliers")
    return [
        [
            name,
            number(row["lower_fence"], 1),
            number(row["upper_fence"], 1),
            whole(row["n_low"]),
            whole(row["n_high"]),
            f"{row['flagged_percent']:.1f}",
        ]
        for name, row in table.iterrows()
    ]


def features() -> Rows:
    table = _stored("modelling_features")
    return [[name, row["type"], row["preparation"]] for name, row in table.iterrows()]


def owner_test() -> Rows:
    table = _stored("owner_type_comparison").astype(float)
    columns = ("all repositories", "without empty-like", "training days only")

    def row(label: str, show: Callable[[pd.Series], str]) -> list[str]:
        return [label, *(show(table[column]) for column in columns)]

    def points(value: float) -> str:
        return f"{100 * value:.1f}"

    return [
        row("Organizations", lambda x: whole(x["n_organization"])),
        row("Users", lambda x: whole(x["n_user"])),
        row("Mann-Whitney U", lambda x: whole(x["u_statistic"])),
        row("p, if rows were independent", lambda x: p_value(x["p_value"])),
        row("Rank-biserial correlation", lambda x: f"{x['rank_biserial']:.3f}"),
        row(
            "95% interval, days resampled",
            lambda x: f"{x['rank_biserial_low']:.3f} to {x['rank_biserial_high']:.3f}",
        ),
        row("Difference in high shares (points)", lambda x: points(x["difference"])),
        row(
            "95% interval, days resampled",
            lambda x: f"{points(x['difference_low'])} to {points(x['difference_high'])}",
        ),
        row(
            "Days for organizations / users, high share",
            lambda x: f"{x['days_organization_higher']:.0f} / {x['days_user_higher']:.0f}",
        ),
        row("p, sign test", lambda x: p_value(x["sign_test_p"])),
        row(
            "Days for organizations / users, ranks",
            lambda x: (
                f"{x['rank_days_organization_higher']:.0f} / {x['rank_days_user_higher']:.0f}"
            ),
        ),
        row("p, sign test on ranks", lambda x: p_value(x["rank_sign_test_p"])),
    ]


# --- Clusters --------------------------------------------------------------------------------


def clusters() -> Rows:
    profiles = _stored("cluster_profiles")
    shares = _read_categories()
    no_license, homepage = (
        shares.loc[("license", "No license")],
        shares.loc[("has_homepage", "True")],
    )
    names = {
        1: "Documented, with topics",
        2: "Younger, without topics",
        3: "Old and inactive",
        4: "Without description",
    }
    return [
        [
            f"{cluster}",
            names[cluster],
            f"{whole(row['repositories'])} ({row['percent']:.0f}%)",
            whole(row["age_days_median"]),
            whole(row["days_since_push_median"]),
            f"{row['size_kb_median'] / 1000:.1f}",
            whole(row["n_topics_median"]),
            whole(row["description_length_median"]),
            f"{no_license[str(cluster)]:.0f}",
            f"{homepage[str(cluster)]:.0f}",
        ]
        for cluster, row in profiles.iterrows()
    ]


def cluster_scores() -> Rows:
    """Silhouettes have three decimals, because the rule for k has a tolerance of 0.01."""
    digits = {"silhouette": 3, "ward_silhouette": 3, "seed_ari_median": 2, "seed_ari_min": 2,
              "bootstrap_ari_median": 2, "bootstrap_ari_p05": 2, "ward_ari": 2}  # fmt: skip
    return [
        [f"{k}", whole(row["inertia"]), *(number(row[name], n) for name, n in digits.items())]
        for k, row in _stored("clustering_k").iterrows()
    ]


def cluster_sensitivity() -> Rows:
    table = _stored("clustering_sensitivity")["ari_with_main_result"]
    return [[_sentence(change), f"{value:.2f}"] for change, value in table.items()]


# --- Models ----------------------------------------------------------------------------------


def comparison() -> Rows:
    runs, times = _stored("cv_summary"), _stored("training_time")["median_s"]
    return [
        [
            label,
            _mean_sd(runs.loc[model], "macro_f1"),
            _mean_sd(runs.loc[model], "accuracy"),
            _mean_sd(runs.loc[model], "weighted_f1"),
            f"{runs.loc[model, 'precision_high_mean']:.2f}",
            f"{runs.loc[model, 'recall_high_mean']:.2f}",
            _mean_sd(runs.loc[model], "ap_high"),
            f"{times[model]:.1f}" if model in times else NONE,
        ]
        for model, label in MODEL_NAMES.items()
    ]


def band_scores() -> Rows:
    runs = _stored("cv_summary")
    return [
        [label, band, *(_mean_sd(runs.loc[model], f"{score}_{band}", 2)
                        for score in ("precision", "recall", "f1"))]
        for model, label in MODEL_NAMES.items()
        for band in BANDS
    ]  # fmt: skip


def variants() -> Rows:
    runs = _stored("cv_summary")
    names = {
        "": "Whole days, random folds (main)",
        "/balanced": "Whole days, bands balanced",
        "/plain": "Single repositories",
        "/without_push": "Main, without days_since_push",
    }
    return [
        [
            label,
            whole(runs.loc[f"random_forest{suffix}", "folds"]),
            *(
                f"{runs.loc[f'{model}{suffix}', f'{score}_mean']:.3f}"
                for model in MODELS
                for score in ("macro_f1", "ap_high")
            ),
        ]
        for suffix, label in names.items()
    ]


def grids() -> Rows:
    results = pd.read_csv(config.TABLES_DIR / "search_results.csv")
    best = results[results["rank"] == 1].drop_duplicates("model").set_index("model")
    return [
        [
            MODEL_NAMES[name],
            "; ".join(f"{key}: {_listed(values)}" for key, values in MODELS[name].grid.items()),
            best.loc[name, "settings"].strip("{}").replace('"', ""),
            f"{best.loc[name, 'macro_f1_mean']:.3f} ± {best.loc[name, 'macro_f1_sd']:.3f}",
        ]
        for name in MODELS
    ]


def years() -> Rows:
    names = ("macro_f1", "accuracy", "precision_high", "recall_high", "ap_high")
    return [
        [year, whole(row["days"]), whole(row["repositories"]), whole(row["high"]),
         *(f"{row[name]:.2f}" for name in names)]
        for year, row in _stored("cv_by_year").iterrows()
    ]  # fmt: skip


def test_result() -> Rows:
    test, runs = _stored("test_scores"), _stored("cv_summary").loc["random_forest"]
    always_low = _stored("test_scores_always_low")["value"]
    return [
        [
            label,
            f"{test.loc[name, 'value']:.3f}",
            f"{test.loc[name, 'low']:.3f} to {test.loc[name, 'high']:.3f}",
            f"{runs[f'{name}_mean']:.3f}",
            f"{always_low[name]:.3f}",
        ]
        for name, label in SCORE_NAMES.items()
    ]


def high_errors() -> Rows:
    parts = {
        "Cross-validation": _stored("cv_high_band_errors"),
        "Test": _stored("test_high_band_errors"),
    }
    names = ("High, found", "High, missed", "Not high, flagged")
    return [
        [
            source,
            name,
            whole(row["repositories"]),
            median(row["median_stars"]),
            median(row["median_days_since_push"]),
            f"{row['median_size_kb'] / 1000:.0f}",
            whole(row["median_n_topics"]),
            f"{row['organization_percent']:.0f}",
        ]
        for source, table in parts.items()
        for name, (_, row) in zip(names, table.iterrows(), strict=True)
    ]


# --- Anomalies -------------------------------------------------------------------------------


def anomaly_methods() -> Rows:
    groups, patterns = _stored("anomaly_groups"), _stored("anomaly_patterns")
    columns = {"all repositories": "all_repositories",
               "all isolation_forest": "isolation_forest", "all lof": "lof"}  # fmt: skip
    from_groups = {
        "repositories": ("Repositories", ",.0f"),
        "median_stars": ("Median stars", ",.0f"),
        "forks_per_star_median": ("Median forks per star", ".2f"),
        "high_percent": ("In the high band (%)", ".1f"),
        "extreme_in_one_value_percent": ("Extreme in at least one value (%)", ".1f"),
    }
    rows = [
        [label, *(format(groups.loc[name, group], spec) for group in columns)]
        for name, (label, spec) in from_groups.items()
    ]
    return rows + [
        [
            f"{_sentence(name)} (%)",
            *(f"{patterns.loc[name, column]:.1f}" for column in columns.values()),
        ]
        for name in patterns.index[:3]
    ]


def anomaly_agreement() -> Rows:
    changes = pd.read_csv(config.TABLES_DIR / "anomaly_sensitivity.csv")
    table = _stored("anomaly_agreement")
    rows = [
        ["Isolation Forest against LOF", f"{share:g}", f"{row['jaccard']:.2f}", _chance(row)]
        for share, row in table.iterrows()
    ]
    seeds = changes[changes["method"] == "isolation_forest"]
    for share, group in seeds.groupby("threshold_percent"):
        limits = f"{group['jaccard'].min():.2f} to {group['jaccard'].max():.2f}"
        rows.append(
            ["Isolation Forest, 10 other seeds", f"{share:g}", limits, _chance(group.iloc[0])]
        )
    for change, group in changes[changes["method"] == "lof"].groupby("change", sort=False):
        rows += [
            [f"LOF, {change} instead of 100", f"{row.threshold_percent:g}", f"{row.jaccard:.2f}",
             f"{row.jaccard_by_chance:.3f}"]
            for row in group.itertuples()
        ]  # fmt: skip
    return rows


# Columns of each method in the check with exchanged stars, with their decimals
CHECK_COLUMNS = (("flagged_before_percent", 1), ("flagged_percent", 1), ("roc_auc", 2))


def anomaly_check() -> Rows:
    """The changed rows by size and direction, and then every group of rows with its total."""
    table = pd.read_csv(config.TABLES_DIR / "anomaly_check_by_change.csv")
    wide = table.set_index(["size", "direction", "method"])
    order = [(size, direction) for size in ("below 3", "3 to 10", "above 10")
             for direction in ("more stars", "fewer stars")]  # fmt: skip
    return [
        [
            size,
            direction,
            whole(wide.loc[(size, direction, "lof"), "changed_rows"]),
            *(
                f"{wide.loc[(size, direction, method), column]:.{digits}f}"
                for method in METHODS
                for column, digits in CHECK_COLUMNS
            ),
        ]
        for size, direction in order
    ] + _anomaly_check_totals()


def _anomaly_check_totals() -> Rows:
    totals, categories = _stored("anomaly_check"), _stored("anomaly_check_categories")

    def group(label: str, prefix: str) -> list[str]:
        cells = [
            f"{totals.loc[method, prefix + column]:.{digits}f}"
            for method in METHODS
            for column, digits in CHECK_COLUMNS
        ]
        rows = totals.loc["lof", "selected_rows" if prefix else "changed_rows"]
        return [label, "all", whole(rows), *cells]

    def category(label: str, name: str) -> list[str]:
        row = categories.loc[name]
        shares = [f"{row[f'{method}_percent']:.1f}" for method in METHODS]
        cells = [cell for share in shares for cell in (NONE, share, NONE)]
        return [label, NONE, whole(row["rows"]), *cells]

    return [
        group("changed", ""),
        category("identical", "selected, stars identical"),
        group("selected", "selected_"),
        category("not selected", "not selected"),
    ]


def anomaly_examples() -> Rows:
    table = pd.read_csv(config.TABLES_DIR / "anomaly_examples.csv", keep_default_na=False)
    names = {"highest score": "highest", "highest score without an extreme value": "not extreme"}
    shown = table.drop_duplicates(["method", "stars", "forks", "open_issues"])
    return [
        [
            METHODS[row.method],
            names[row.chosen_as],
            whole(row.stars),
            whole(row.forks),
            whole(row.open_issues),
            f"{row.age_years:.1f}",
            whole(row.days_since_push),
            row.owner_type,
            row.language,
        ]
        for row in shown.itertuples()
    ]


# --- Formats ---------------------------------------------------------------------------------


def number(value: float, digits: int) -> str:
    """Format with thousands separators and a real minus sign, and never as minus zero."""
    return f"{round(value, digits) + 0.0:,.{digits}f}".replace("-", MINUS)


def p_value(value: float) -> str:
    """Show the power of ten of a small p-value. Below 1e-15 the exact value means nothing."""
    if np.isnan(value):
        return NONE
    if value >= 0.001:
        return number(value, 3)
    if value < SMALLEST_P:
        return f"< 10{MINUS_POWER}{str(15).translate(SUPERSCRIPT)}"
    digits, power = f"{value:.1e}".split("e-")
    return f"{digits}{TIMES}10{MINUS_POWER}{str(int(power)).translate(SUPERSCRIPT)}"


def whole(value: float) -> str:
    return number(value, 0)


def median(value: float) -> str:
    """Show a median as a whole number, or with one decimal if it lies between two numbers."""
    return number(value, 0 if float(value).is_integer() else 1)


def short(value: float) -> str:
    """Three significant digits or whole numbers, and powers of ten above ten million."""
    size = abs(value)
    if size >= 1e7:
        power = int(np.floor(np.log10(size)))
        return f"{value / 10**power:.2f}{TIMES}10{str(power).translate(SUPERSCRIPT)}"
    if size >= 100 or float(value).is_integer():
        return whole(value)
    return number(value, 1 if size >= 10 else 2)


def _mean_sd(row: Mapping[str, float], score: str, digits: int = 3) -> str:
    return f"{row[f'{score}_mean']:.{digits}f} ± {row[f'{score}_sd']:.{digits}f}"


def _chance(row: Mapping[str, float]) -> str:
    return f"{row['jaccard_by_chance']:.3f}"


def _listed(values: Iterable[object]) -> str:
    return ", ".join("none" if value is None else str(value) for value in values)


def _sentence(text: str) -> str:
    return text[0].upper() + text[1:]


def _read_categories() -> pd.DataFrame:
    path = config.TABLES_DIR / "cluster_categories.csv"
    return pd.read_csv(path, index_col=["category", "level"], keep_default_na=False)


def _stored(name: str) -> pd.DataFrame:
    table = pd.read_csv(config.TABLES_DIR / f"{name}.csv", index_col=0)
    return table if name != "cv_by_year" else table.set_axis(table.index.astype(str))
