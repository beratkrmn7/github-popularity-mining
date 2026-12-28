"""Check every cell of the report tables against the stored value that belongs there.

For each table this module states a second time, independent of ``src.report_tables``, which
stored value stands under which column header. It reads the files with the csv module only.
A cell in the wrong row or column, or a column under the wrong header, is therefore noticed.
"""

from __future__ import annotations

import csv
import json
import re
from collections.abc import Callable, Mapping, Sequence

from src import config

Stored = dict[str, str]
Expected = str | list[float]  # an exact text, or the numbers of the cell in their order
Row = dict[str, Expected]  # column header -> expected content
MODELS = {
    "Always “low”": "most_frequent",
    "Random guess by share": "stratified",
    "Logistic regression": "logistic_regression",
    "Random forest": "random_forest",
    "Gradient boosting": "gradient_boosting",
}
FOREST, LOF = "isolation_forest", "lof"


def check_tables(tables: Mapping[str, list[list[str]]], source: str) -> list[str]:
    """Compare all tables with the stored files and with the headers in the report source."""
    problems = [f"table {name} has no rule" for name in tables.keys() - RULES.keys()]
    for name, rule in RULES.items():
        rows = rule()
        if headers(source, name) != list(rows[0]):
            problems.append(f"table {name}: the headers differ from the rule")
        if len(rows) != len(tables[name]):
            problems.append(f"table {name}: {len(tables[name])} rows instead of {len(rows)}")
        problems += [
            f"table {name}, row {i}, {header or 'label'}: {cell} instead of {expected}"
            for i, (row, cells) in enumerate(zip(rows, tables[name], strict=False), start=1)
            for (header, expected), cell in zip(row.items(), cells, strict=True)
            if not agrees(cell, expected)
        ]
    return problems


def agrees(cell: str, expected: Expected) -> bool:
    if isinstance(expected, str):
        return cell == expected
    shown = numbers_in_cell(cell)
    return len(shown) == len(expected) and all(map(rounds_to, expected, shown))


def numbers_in_cell(cell: str) -> list[str]:
    """Return the numbers of a cell. Powers of ten are written out, names are left alone."""
    powers = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹", "0123456789")
    match = re.fullmatch(r"([\d.]+)\N{MULTIPLICATION SIGN}10(⁻?)([⁰¹²³⁴⁵⁶⁷⁸⁹]+)", cell)
    if match:
        return [f"{match[1]}e{'-' if match[2] else ''}{match[3].translate(powers)}"]
    return re.findall(r"(?<![\w-])\N{MINUS SIGN}?\d+(?:[.,]\d+)*(?![\w-])", cell)


def rounds_to(value: float, shown: str) -> bool:
    """Tell whether a stored value is shown correctly at the precision of the cell."""
    text = shown.replace(",", "").replace("\N{MINUS SIGN}", "-")
    digits, _, power = text.partition("e")
    decimals = len(digits.partition(".")[2])
    unit = 10.0 ** (int(power or 0) - decimals)
    return abs(value - float(text)) <= unit / 2 * (1 + 1e-9)


def headers(source: str, name: str) -> list[str]:
    """Return the column headers that stand in report.typ for a table."""
    if name == "frequencies":  # printed as two tables, language and license
        return ["", "Language" if '"Language", "Rows", "%"' in source else "?", "Rows", "%"]
    found = re.search(rf'"{name}",\n.*\n.*\n\s*\((".*")\),\n', source)
    return re.findall(r'"([^"]*)"', found[1]) if found else []


def read(name: str) -> list[Stored]:
    """Read a stored table. The first column is also available under the name ``key``."""
    with (config.TABLES_DIR / f"{name}.csv").open(encoding="utf-8", newline="") as file:
        names, *rows = csv.reader(file)
    return [{"key": row[0], **dict(zip(names, row, strict=True))} for row in rows]


def keyed(name: str) -> dict[str, Stored]:
    return {row["key"]: row for row in read(name)}


def pick(row: Stored, *columns: str, scale: float = 1) -> list[float]:
    return [float(row[column]) * scale for column in columns]


# --- One rule for each table -----------------------------------------------------------------


def _descriptives() -> list[Row]:
    table = keyed("descriptives_all")
    columns = {"age (days)": "age_days", "last push (days)": "days_since_push",
               "size (KB)": "size_kb", "topics": "n_topics",
               "descr. length": "description_length", "stars": "stars", "forks": "forks",
               "open issues": "open_issues"}  # fmt: skip
    rows = {"Mean": "mean", "Median": "median", "Mode": "mode", "Variance": "variance",
            "Std. deviation": "sd", "Minimum": "min", "First quartile": "q1",
            "Third quartile": "q3", "Maximum": "max", "IQR": "iqr", "Skewness": "skewness",
            "Excess kurtosis": "excess_kurtosis", "CV (%)": "cv_percent"}  # fmt: skip
    return [
        {"": label, **{header: pick(table[name], stat) for header, name in columns.items()}}
        for label, stat in rows.items()
    ]


def _frequencies() -> list[Row]:
    with (config.TABLES_DIR / "frequencies.csv").open(encoding="utf-8", newline="") as file:
        rows = list(csv.reader(file))[1:]
    return [
        {"": field, "Language": level, "Rows": [float(count)], "%": [float(percent)]}
        for field, level, count, percent in rows
        if field in ("language", "license")
    ]


def _normality() -> list[Row]:
    rows = []
    for row in read("normality"):
        _, _, skewness, kurtosis, statistic, p_value, rejected = row.values()
        small = float(p_value) < 0.001
        rows.append({"Variable": row["key"], "Skewness": [float(skewness)],
                     "Excess kurtosis": [float(kurtosis)], "K²": [float(statistic)],
                     "p": "< 0.001" if small else [float(p_value)],
                     "Shapiro-Wilk rejects (%)": [float(rejected)]})  # fmt: skip
    return rows


def _outliers() -> list[Row]:
    columns = {"Lower limit": "lower_fence", "Upper limit": "upper_fence", "Below": "n_low",
               "Above": "n_high", "Flagged (%)": "flagged_percent"}  # fmt: skip
    return _plain("outliers", "Variable", columns)


def _features() -> list[Row]:
    return [
        {
            "Predictor": row["key"],
            "Type": row["type"],
            "Preparation, fitted on the training rows": row["preparation"],
        }
        for row in read("modelling_features")
    ]


def _clusters() -> list[Row]:
    names = ("Documented, with topics", "Younger, without topics", "Old and inactive",
             "Without description")  # fmt: skip
    shares = {(row["category"], row["level"]): row for row in read("cluster_categories")}
    return [
        {
            "": row["key"],
            "Description": name,
            "Repositories": pick(row, "repositories", "percent"),
            "Age (days)": pick(row, "age_days_median"),
            "Last push (days)": pick(row, "days_since_push_median"),
            "Size (MB)": pick(row, "size_kb_median", scale=1 / 1000),
            "Topics": pick(row, "n_topics_median"),
            "Descr. length": pick(row, "description_length_median"),
            "No license (%)": pick(shares["license", "No license"], row["key"]),
            "Homepage (%)": pick(shares["has_homepage", "True"], row["key"]),
        }
        for row, name in zip(read("cluster_profiles"), names, strict=True)
    ]


def _cluster_scores() -> list[Row]:
    columns = {"Inertia": "inertia", "Silhouette": "silhouette",
               "Silhouette, Ward": "ward_silhouette", "Seeds, median": "seed_ari_median",
               "Seeds, worst": "seed_ari_min", "Days, median": "bootstrap_ari_median",
               "Days, 5% quantile": "bootstrap_ari_p05",
               "K-means and Ward": "ward_ari"}  # fmt: skip
    return _plain("clustering_k", "k", columns)


def _cluster_sensitivity() -> list[Row]:
    return [
        {"Change": row["key"][0].upper() + row["key"][1:], "ARI": pick(row, "ari_with_main_result")}
        for row in read("clustering_sensitivity")
    ]


def _owner_test() -> list[Row]:
    table = keyed("owner_type_comparison")
    columns = {"All 60 days": "all repositories", "Without empty-like": "without empty-like",
               "48 training days": "training days only"}  # fmt: skip
    points = 100.0
    rows: tuple[tuple[str, tuple[str, ...], float], ...] = (
        ("Organizations", ("n_organization",), 1),
        ("Users", ("n_user",), 1),
        ("Mann-Whitney U", ("u_statistic",), 1),
        ("p, if rows were independent", ("p_value",), 1),
        ("Rank-biserial correlation", ("rank_biserial",), 1),
        ("95% interval, days resampled", ("rank_biserial_low", "rank_biserial_high"), 1),
        ("Difference in high shares (points)", ("difference",), points),
        ("95% interval, days resampled", ("difference_low", "difference_high"), points),
        ("Days for organizations / users, high share",
         ("days_organization_higher", "days_user_higher"), 1),
        ("p, sign test", ("sign_test_p",), 1),
        ("Days for organizations / users, ranks",
         ("rank_days_organization_higher", "rank_days_user_higher"), 1),
        ("p, sign test on ranks", ("rank_sign_test_p",), 1),
    )  # fmt: skip

    def expected(names: tuple[str, ...], column: str, scale: float) -> Expected:
        values = [float(table[name][column]) * scale for name in names]
        is_tiny = names[0].endswith(("p_value", "test_p")) and values[0] < 1e-15
        return "< 10⁻¹⁵" if is_tiny else values

    return [
        {"": label, **{header: expected(names, column, scale)
                       for header, column in columns.items()}}
        for label, names, scale in rows
    ]  # fmt: skip


def _comparison() -> list[Row]:
    runs, times = keyed("cv_summary"), keyed("training_time")
    return [
        {
            "Model": label,
            "Macro F1": pick(runs[model], "macro_f1_mean", "macro_f1_sd"),
            "Accuracy": pick(runs[model], "accuracy_mean", "accuracy_sd"),
            "Weighted F1": pick(runs[model], "weighted_f1_mean", "weighted_f1_sd"),
            "Prec. high": pick(runs[model], "precision_high_mean"),
            "Rec. high": pick(runs[model], "recall_high_mean"),
            "Avg. prec. high": pick(runs[model], "ap_high_mean", "ap_high_sd"),
            "Fit (s)": pick(times[model], "median_s") if model in times else "\u2013",
        }
        for label, model in MODELS.items()
    ]


def _band_scores() -> list[Row]:
    runs = keyed("cv_summary")
    scores = {"Precision": "precision", "Recall": "recall", "F1": "f1"}
    return [
        {"Model": label, "Band": band,
         **{header: pick(runs[model], f"{score}_{band}_mean", f"{score}_{band}_sd")
            for header, score in scores.items()}}
        for label, model in MODELS.items()
        for band in ("low", "medium", "high")
    ]  # fmt: skip


def _variants() -> list[Row]:
    runs = keyed("cv_summary")
    names = {"Whole days, random folds (main)": "", "Whole days, bands balanced": "/balanced",
             "Single repositories": "/plain",
             "Main, without days_since_push": "/without_push"}  # fmt: skip
    columns = {"Logistic": "logistic_regression", "Forest": "random_forest",
               "Boosting": "gradient_boosting"}  # fmt: skip
    scores = {"F1": "macro_f1_mean", "AP": "ap_high_mean"}
    return [
        {"Validation": label, "Folds": pick(runs[f"random_forest{suffix}"], "folds"),
         **{f"{short}, {score}": pick(runs[model + suffix], column)
            for short, model in columns.items() for score, column in scores.items()}}
        for label, suffix in names.items()
    ]  # fmt: skip


def _grids() -> list[Row]:
    results = read("search_results")
    best = {row["model"]: row for row in reversed(results) if row["rank"] == "1"}
    return [
        {
            "Model": label,
            "Grid": _grid(model, results),
            "Best setting": re.sub(r'[{}"]', "", best[model]["settings"]),
            "Macro F1": pick(best[model], "macro_f1_mean", "macro_f1_sd"),
        }
        for label, model in list(MODELS.items())[2:]
    ]


def _grid(model: str, results: Sequence[Stored]) -> str:
    """Collect the grid from the settings that were tried, in the order of the report."""
    tried = [json.loads(row["settings"]) for row in results if row["model"] == model]
    order = {"alpha": None, "max_features": ("sqrt", 0.3), "class_weight": (None, "balanced")}
    parts = []
    for name in _grid_names(model):
        values = {setting[name] for setting in tried}
        listed = order.get(name) or sorted(values)
        parts.append(f"{name}: {', '.join('none' if v is None else str(v) for v in listed)}")
        if set(listed) != values:
            parts.append("differs from the search")
    return "; ".join(parts)


def _grid_names(model: str) -> tuple[str, ...]:
    names = {"logistic_regression": ("alpha",),
             "random_forest": ("min_samples_leaf", "max_features"),
             "gradient_boosting": ("learning_rate", "max_iter", "max_leaf_nodes")}  # fmt: skip
    return (*names[model], "class_weight")


def _years() -> list[Row]:
    columns = {"Days": "days", "Repositories": "repositories", "High": "high",
               "Macro F1": "macro_f1", "Accuracy": "accuracy", "Prec. high": "precision_high",
               "Rec. high": "recall_high", "Avg. prec. high": "ap_high"}  # fmt: skip
    return _plain("cv_by_year", "Year", columns)


def _test_result() -> list[Row]:
    test, forest = keyed("test_scores"), keyed("cv_summary")["random_forest"]
    trivial = keyed("test_scores_always_low")
    names = {"Macro F1": "macro_f1", "Accuracy": "accuracy", "Weighted F1": "weighted_f1",
             "F1, low": "f1_low", "F1, medium": "f1_medium", "F1, high": "f1_high",
             "Precision, high": "precision_high", "Recall, high": "recall_high",
             "Average precision, high": "ap_high"}  # fmt: skip
    return [
        {
            "Score": label,
            "Test": pick(test[name], "value"),
            "95% interval": pick(test[name], "low", "high"),
            "Cross-validation": pick(forest, f"{name}_mean"),
            "Always “low”": pick(trivial[name], "value"),
        }
        for label, name in names.items()
    ]


def _high_errors() -> list[Row]:
    files = {"Cross-validation": "cv_high_band_errors", "Test": "test_high_band_errors"}
    groups = {"High, found": "true positive (high, found)",
              "High, missed": "false negative (high, missed)",
              "Not high, flagged": "false positive (not high, flagged)"}  # fmt: skip
    return [
        {
            "Rows": rows,
            "Group": group,
            "Count": pick(row, "repositories"),
            "Stars": pick(row, "median_stars"),
            "Last push (days)": pick(row, "median_days_since_push"),
            "Size (MB)": pick(row, "median_size_kb", scale=1 / 1000),
            "Topics": pick(row, "median_n_topics"),
            "Organization (%)": pick(row, "organization_percent"),
        }
        for rows, file in files.items()
        for group, row in ((label, keyed(file)[key]) for label, key in groups.items())
    ]


def _anomaly_methods() -> list[Row]:
    groups, patterns = keyed("anomaly_groups"), keyed("anomaly_patterns")
    first = {"Repositories": "repositories", "Median stars": "median_stars",
             "Median forks per star": "forks_per_star_median",
             "In the high band (%)": "high_percent",
             "Extreme in at least one value (%)": "extreme_in_one_value_percent"}  # fmt: skip
    second = {"More forks than stars (%)": "more forks than stars", "No forks (%)": "no forks",
              "More open issues than stars (%)": "more open issues than stars"}  # fmt: skip
    return [
        {
            "": label,
            "All repositories": pick(groups[name], "all repositories"),
            "Isolation Forest": pick(groups[name], "all isolation_forest"),
            "LOF": pick(groups[name], "all lof"),
        }
        for label, name in first.items()
    ] + [
        {
            "": label,
            "All repositories": pick(patterns[name], "all_repositories"),
            "Isolation Forest": pick(patterns[name], FOREST),
            "LOF": pick(patterns[name], LOF),
        }
        for label, name in second.items()
    ]


def _anomaly_agreement() -> list[Row]:
    def row(label: str, share: float, values: list[float], chance: Stored) -> Row:
        return {"Comparison": label, "Top (%)": [share], "Jaccard index": values,
                "By chance": pick(chance, "jaccard_by_chance")}  # fmt: skip

    def changed(method: str, share: float, start: str) -> list[Stored]:
        return [change for change in read("anomaly_sensitivity")
                if change["method"] == method and change["change"].startswith(start)
                and float(change["threshold_percent"]) == share]  # fmt: skip

    shares = (0.5, 1.0, 2.0)
    between = [
        row("Isolation Forest against LOF", float(found["key"]), pick(found, "jaccard"), found)
        for found in read("anomaly_agreement")
    ]
    seeds = []
    for share in shares:
        runs = changed(FOREST, share, "seed")
        values = [float(run["jaccard"]) for run in runs]
        name = f"Isolation Forest, {len(runs)} other seeds"
        seeds.append(row(name, share, [min(values), max(values)], runs[0]))
    neighbours = []
    for number in (50, 200):
        for share in shares:
            (run,) = changed(LOF, share, f"{number} ")
            name = f"LOF, {number} neighbours instead of 100"
            neighbours.append(row(name, share, pick(run, "jaccard"), run))
    return between + seeds + neighbours


def _anomaly_check() -> list[Row]:
    table = {
        (row["size"], row["direction"], row["method"]): row
        for row in read("anomaly_check_by_change")
    }
    totals, categories = keyed("anomaly_check"), keyed("anomaly_check_categories")

    def by_method(rows: Mapping[str, Stored], prefix: str = "") -> Row:
        return {
            f"{name}, {header}": pick(rows[method], prefix + column)
            for name, method in {"Forest": FOREST, "LOF": LOF}.items()
            for header, column in {
                "before (%)": "flagged_before_percent",
                "flagged (%)": "flagged_percent",
                "ROC AUC": "roc_auc",
            }.items()
        }

    def category(label: str, name: str) -> Row:
        row = categories[name]
        return {"Factor": label, "Direction": "\u2013", "Rows": pick(row, "rows"),
                "Forest, before (%)": "\u2013",
                "Forest, flagged (%)": pick(row, f"{FOREST}_percent"),
                "Forest, ROC AUC": "\u2013",
                "LOF, before (%)": "\u2013", "LOF, flagged (%)": pick(row, f"{LOF}_percent"),
                "LOF, ROC AUC": "\u2013"}  # fmt: skip

    changes: list[Row] = [
        {
            "Factor": size,
            "Direction": direction,
            "Rows": pick(table[size, direction, LOF], "changed_rows"),
            **by_method({name: table[size, direction, name] for name in (FOREST, LOF)}),
        }
        for size in ("below 3", "3 to 10", "above 10")
        for direction in ("more stars", "fewer stars")
    ]
    return [
        *changes,
        {"Factor": "changed", "Direction": "all", "Rows": pick(totals[LOF], "changed_rows"),
         **by_method(totals)},
        category("identical", "selected, stars identical"),
        {"Factor": "selected", "Direction": "all", "Rows": pick(totals[LOF], "selected_rows"),
         **by_method(totals, "selected_")},
        category("not selected", "not selected"),
    ]  # fmt: skip


def _anomaly_examples() -> list[Row]:
    methods = {FOREST: "Isolation Forest", LOF: "LOF"}
    reasons = {"highest score": "highest",
               "highest score without an extreme value": "not extreme"}  # fmt: skip
    rows, seen = [], set()
    for row in read("anomaly_examples"):
        case = tuple(row[name] for name in ("method", "stars", "forks", "open_issues"))
        if case in seen:  # selected by both rules
            continue
        seen.add(case)
        rows.append({
            "Method": methods[row["method"]], "Chosen as": reasons[row["chosen_as"]],
            "Stars": pick(row, "stars"), "Forks": pick(row, "forks"),
            "Issues": pick(row, "open_issues"), "Age (years)": pick(row, "age_years"),
            "Last push (days)": pick(row, "days_since_push"), "Owner": row["owner_type"],
            "Language": row["language"],
        })  # fmt: skip
    return rows


def _plain(file: str, first: str, columns: Mapping[str, str]) -> list[Row]:
    """A table whose rows are the rows of one stored file."""
    return [
        {first: row["key"], **{header: pick(row, name) for header, name in columns.items()}}
        for row in read(file)
    ]


RULES: dict[str, Callable[[], list[Row]]] = {
    "descriptives": _descriptives,
    "frequencies": _frequencies,
    "normality": _normality,
    "outliers": _outliers,
    "features": _features,
    "clusters": _clusters,
    "cluster_scores": _cluster_scores,
    "cluster_sensitivity": _cluster_sensitivity,
    "owner_test": _owner_test,
    "comparison": _comparison,
    "band_scores": _band_scores,
    "variants": _variants,
    "grids": _grids,
    "years": _years,
    "test_result": _test_result,
    "high_errors": _high_errors,
    "anomaly_methods": _anomaly_methods,
    "anomaly_agreement": _anomaly_agreement,
    "anomaly_check": _anomaly_check,
    "anomaly_examples": _anomaly_examples,
}
