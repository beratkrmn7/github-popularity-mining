"""Run the anomaly detection of docs/PROPOSAL.md, Amendment 5, and write its tables.

Run from the project root (one to two minutes):

    python -m src.run_anomaly
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from src import anomaly as an
from src import config

N_WORKERS = 6
SHARES = (0.005, 0.01, 0.02)
OTHER_SEEDS = tuple(range(1, 11))
OTHER_NEIGHBORS = (50, 200)
CHECK_SEEDS = tuple(range(1, 21))
FEW_STARS = 20
SCORES = config.PROCESSED_DIR / "anomaly_scores.csv"
SUMMARY = config.TABLES_DIR / "anomaly_summary.json"


def main() -> None:
    rows = an.load_rows()
    rows = rows.assign(extreme_in_one_value=an.extreme_in_one_value(rows))
    values = an.feature_matrix(rows)
    scores = {name: method(values) for name, method in an.METHODS.items()}
    flags = {name: an.flag(score) for name, score in scores.items()}
    pd.DataFrame(scores).rename_axis("row").round(6).to_csv(SCORES, lineterminator="\n")
    _write(agreement(scores), "anomaly_agreement")
    _write(sensitivity(values, scores), "anomaly_sensitivity")
    write_review(rows, scores, flags)
    checked = check(rows, flags)
    _write(summarise_check(checked), "anomaly_check")
    _write(summarise_check(checked, ["size", "direction"]), "anomaly_check_by_change")
    _write(count_categories(checked, len(rows)), "anomaly_check_categories")
    summary = summarise(rows, scores, flags)
    SUMMARY.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(summary, indent=2))


def agreement(scores: dict[str, np.ndarray]) -> pd.DataFrame:
    """Compare the sets of the two methods at every threshold."""
    table = {}
    for share in SHARES:
        forest, lof = (an.flag(scores[name], share) for name in an.METHODS)
        table[share * 100] = _compare(forest, lof)
    return pd.DataFrame(table).T.rename_axis("threshold_percent")


def sensitivity(values: pd.DataFrame, scores: dict[str, np.ndarray]) -> pd.DataFrame:
    """Compare the main set of each method with the set after one change, at every threshold."""
    tasks = [
        *(("isolation_forest", f"seed {seed}", an.forest_scores, seed) for seed in OTHER_SEEDS),
        *(("lof", f"{k} neighbours", an.lof_scores, k) for k in OTHER_NEIGHBORS),
    ]
    results = _parallel(delayed(run)(values, setting) for _, _, run, setting in tasks)
    table = [
        {
            "method": method,
            "change": change,
            "threshold_percent": share * 100,
            **_compare(an.flag(scores[method], share), an.flag(other, share)),
        }
        for (method, change, _, _), other in zip(tasks, results, strict=True)
        for share in SHARES
    ]
    return pd.DataFrame(table).set_index("method")


def write_review(
    rows: pd.DataFrame, scores: dict[str, np.ndarray], flags: dict[str, np.ndarray]
) -> None:
    """Describe all flagged rows, their creation years and a few examples chosen by rule."""
    groups = pd.Series(an.group_of(*flags.values()), rows.index)
    described = {name: an.describe_group(rows[groups == name]) for name in groups.unique()}
    described |= {f"all {name}": an.describe_group(rows[mask]) for name, mask in flags.items()}
    described["all repositories"] = an.describe_group(rows)
    _write(pd.DataFrame(described).rename_axis("measure"), "anomaly_groups")
    years = pd.to_datetime(rows["created_day"]).dt.year
    by_year = pd.DataFrame(flags, rows.index).groupby(years).mean() * 100
    by_year.insert(0, "repositories", years.value_counts())
    _write(by_year.rename_axis("year"), "anomaly_by_year")
    marks = an.patterns(rows).assign(**{"any of the three": lambda table: table.any(axis=1)})
    shares = {name: marks[mask].mean() * 100 for name, mask in flags.items()}
    table = pd.DataFrame({"all_repositories": marks.mean() * 100, **shares})
    _write(table.rename_axis("pattern"), "anomaly_patterns")
    chosen = {name: an.examples(rows, score) for name, score in scores.items()}
    _write(pd.concat(chosen, names=["method"]), "anomaly_examples")


def check(rows: pd.DataFrame, flags: dict[str, np.ndarray]) -> pd.DataFrame:
    """Keep one record per selected row, repetition and method, also if its stars stay equal."""
    counts = rows[list(an.FEATURES)]
    return pd.concat(
        _parallel(delayed(check_once)(counts, flags, seed) for seed in CHECK_SEEDS),
        ignore_index=True,
    )


def check_once(counts: pd.DataFrame, flags: dict[str, np.ndarray], seed: int) -> pd.DataFrame:
    """Fit both methods on a table with exchanged stars and look up the selected rows."""
    exchanged, selected = an.exchange_stars(counts, seed)
    values = an.feature_matrix(exchanged)
    before, after = counts["stars"].iloc[selected], exchanged["stars"].iloc[selected]
    categories = an.category_of(counts["stars"], exchanged["stars"], selected)
    results = []
    for name, method in an.METHODS.items():
        scores = method(values)
        flagged = an.flag(scores)
        results.append(
            pd.DataFrame(
                {
                    "seed": seed,
                    "method": name,
                    "category": categories[selected],
                    "size": an.size_of_change(before, after),
                    "direction": an.direction_of_change(before, after),
                    "flagged": flagged[selected],
                    "flagged_before": flags[name][selected],
                    # Planned comparison group, and the group that really kept its stars
                    "beats_not_selected": _share_beaten(
                        scores[selected], scores[categories == an.NOT_SELECTED]
                    ),
                    "beats_unchanged": _share_beaten(
                        scores[selected], scores[categories != an.CHANGED]
                    ),
                    "flags_not_selected": int(flagged[categories == an.NOT_SELECTED].sum()),
                }
            )
        )
    return pd.concat(results)


def summarise_check(checked: pd.DataFrame, by: list[str] | None = None) -> pd.DataFrame:
    """Pool the repetitions for the rows whose stars really changed.

    Without ``by``, the columns ``selected_*`` add the planned version of the check. It counts all
    selected rows, also those that received an equal number of stars, and compares them with the
    rows that were not selected.
    """
    changed = checked[checked["category"] == an.CHANGED]
    table = _pool(changed, ["method", *(by or [])], "beats_unchanged")
    table = table.rename(columns={"rows": "changed_rows"})
    if by:
        return table
    selected = _pool(checked, ["method"], "beats_not_selected")
    table = table.join(_spread(changed, "beats_unchanged"))
    selected = selected.join(_spread(checked, "beats_not_selected")).add_prefix("selected_")
    unchanged = selected["selected_rows"] - table["changed_rows"]
    return table.join(selected).assign(unchanged_draws=unchanged)


def count_categories(checked: pd.DataFrame, n_rows: int) -> pd.DataFrame:
    """Count rows and flags over all repetitions. Every row of a table is in one category."""
    n_seeds = checked["seed"].nunique()
    one_method = checked[checked["method"] == checked["method"].iloc[0]]
    in_selection = one_method["category"].value_counts()
    rows = in_selection.reindex(list(an.CATEGORIES), fill_value=0)
    rows[an.NOT_SELECTED] = n_seeds * n_rows - len(one_method)
    table = pd.DataFrame({"rows": rows}).rename_axis("category")
    for method, records in checked.groupby("method"):
        flagged = records.groupby("category")["flagged"].sum().reindex(table.index, fill_value=0)
        flagged[an.NOT_SELECTED] = records.groupby("seed")["flags_not_selected"].first().sum()
        table[f"{method}_flagged"] = flagged.astype(int)
        table[f"{method}_percent"] = flagged / rows * 100
    return table


def _share_beaten(scores: np.ndarray, others: np.ndarray) -> np.ndarray:
    """Share of the other rows with a lower score, ties as half. Its mean is the ROC AUC."""
    others = np.sort(others)
    below, upto = (np.searchsorted(others, scores, side) for side in ("left", "right"))
    return (below + upto) / 2 / len(others)


def _pool(records: pd.DataFrame, by: list[str], beaten: str) -> pd.DataFrame:
    grouped = records.groupby(by)
    return pd.DataFrame(
        {
            "rows": grouped.size(),
            "flagged": grouped["flagged"].sum(),
            "flagged_percent": grouped["flagged"].mean() * 100,
            "flagged_before_percent": grouped["flagged_before"].mean() * 100,
            "roc_auc": grouped[beaten].mean(),
        }
    )


def _spread(records: pd.DataFrame, beaten: str) -> pd.DataFrame:
    """Standard deviation between the repetitions."""
    by_seed = records.groupby(["method", "seed"])[["flagged", beaten]].mean()
    spread = by_seed.groupby("method").std()
    return pd.DataFrame(
        {"flagged_percent_sd": spread["flagged"] * 100, "roc_auc_sd": spread[beaten]}
    )


def summarise(
    rows: pd.DataFrame, scores: dict[str, np.ndarray], flags: dict[str, np.ndarray]
) -> dict:
    """Collect the single numbers of the analysis."""
    empty = rows["is_empty_like"].to_numpy()
    either = np.any(list(flags.values()), axis=0)
    return {
        "rows": len(rows),
        "distinct_rows": len(rows[list(an.FEATURES)].drop_duplicates()),
        "largest_group_of_identical_rows": int(rows.groupby(list(an.FEATURES)).size().max()),
        "flagged": {name: int(mask.sum()) for name, mask in flags.items()},
        "flagged_by_both": int(np.all(list(flags.values()), axis=0).sum()),
        "flagged_by_either": int(either.sum()),
        "score_limit": {name: float(scores[name][mask].min()) for name, mask in flags.items()},
        "spearman_of_scores": float(pd.DataFrame(scores).corr("spearman").iloc[0, 1]),
        "limit_of_extreme_value": {
            name: int(rows.loc[an.flag(rows[name]), name].min()) for name in an.COUNTS
        },
        "extreme_in_one_value_percent": float(rows["extreme_in_one_value"].mean() * 100),
        "without_forks": describe_without_forks(rows, flags["lof"]),
        "empty_like": int(empty.sum()),
        "empty_like_flagged": {name: int(mask[empty].sum()) for name, mask in flags.items()},
    }


def describe_without_forks(rows: pd.DataFrame, lof: np.ndarray) -> dict[str, float]:
    """Show how common it is to have no fork, for few and for more stars."""
    no_forks = rows["forks"] == 0
    few_stars = rows["stars"] <= FEW_STARS
    return {
        "percent_up_to_20_stars": float(no_forks[few_stars].mean() * 100),
        "percent_above_20_stars": float(no_forks[~few_stars].mean() * 100),
        "median_stars_of_lof_flags": float(rows.loc[no_forks & lof, "stars"].median()),
    }


# --- Helpers ---------------------------------------------------------------------------------


def _compare(first: np.ndarray, second: np.ndarray) -> dict[str, float]:
    return {
        "first": int(first.sum()),
        "second": int(second.sum()),
        "shared": int((first & second).sum()),
        "jaccard": an.jaccard(first, second),
        "jaccard_by_chance": an.chance_jaccard(first, second),
    }


def _parallel(tasks: object) -> list:
    return Parallel(n_jobs=N_WORKERS)(tasks)


def _write(table: pd.DataFrame, name: str) -> None:
    table.to_csv(config.TABLES_DIR / f"{name}.csv", lineterminator="\n")


if __name__ == "__main__":
    main()
