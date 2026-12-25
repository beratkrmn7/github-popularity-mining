"""Tables that describe stored predictions: by year, without empty-like rows, and the errors.

Nothing is fitted here. Run from the project root:

    python -m src.evaluation held-out   (after src.compare)
    python -m src.evaluation test       (after src.final_test)
"""

from __future__ import annotations

import sys

import pandas as pd

from src import config
from src.compare import HELD_OUT
from src.features import GROUP, NUMERIC_PREDICTORS, TARGET
from src.final_test import TEST_PREDICTIONS
from src.prepare import CLEAN_TABLE
from src.scoring import HIGH, count_confusions, score_predictions, with_intervals
from src.split import BANDS, TEST

NEAR_FACTOR = 2  # "near" a band limit means at most twice or at least half of it
LIMITS = {
    ("low", "medium"): config.MEDIUM_MIN_STARS,
    ("medium", "high"): config.HIGH_MIN_STARS,
}


def main(which: str) -> None:
    table = pd.read_csv(CLEAN_TABLE, keep_default_na=False)
    if which == "held-out":
        held_out = join_rows(pd.read_csv(HELD_OUT), table)
        _write(by_year(held_out), "cv_by_year")
        _write(with_and_without_empty_like(held_out), "cv_without_empty_like")
        _write(near_limits(held_out), "cv_errors_near_limits")
        _write(high_band_errors(held_out), "cv_high_band_errors")
    elif which == "test":
        test = join_rows(pd.read_csv(TEST_PREDICTIONS), table)
        require_whole_test_set(test, table)
        _write(with_intervals(test), "test_scores")
        _write(with_intervals(test[~test["is_empty_like"]]), "test_scores_without_empty_like")
        _write(confusion_table(test), "test_confusion")
        _write(near_limits(test), "test_errors_near_limits")
        _write(high_band_errors(test), "test_high_band_errors")
    else:
        raise ValueError(f"Choose held-out or test, not {which!r}.")


def join_rows(predictions: pd.DataFrame, table: pd.DataFrame) -> pd.DataFrame:
    """Add the stored characteristics of each repository to its predictions."""
    joined = predictions.join(table, on="row")
    if joined[TARGET].isna().any():
        raise ValueError("Some predictions belong to no row of the analysis table.")
    return joined


def require_whole_test_set(test: pd.DataFrame, table: pd.DataFrame) -> None:
    """Stop unless every test row was predicted exactly once."""
    if sorted(test["row"]) != table.index[table["split"] == TEST].to_list():
        raise ValueError("The stored predictions do not cover every test row exactly once.")


def by_year(held_out: pd.DataFrame) -> pd.DataFrame:
    """Score every creation year. Values are means over the repetitions."""
    years = held_out[GROUP].str[:4].rename("year")
    return _mean_over_seeds(held_out, years)


def with_and_without_empty_like(held_out: pd.DataFrame) -> pd.DataFrame:
    """Score all rows and the rows that are not empty-like. The predictions are the same."""
    parts = {
        "all repositories": held_out,
        "without empty-like": held_out[~held_out["is_empty_like"]],
    }
    return pd.concat(
        {
            name: _mean_over_seeds(part, pd.Series(name, index=part.index))
            for name, part in parts.items()
        }
    ).droplevel(0)


def _mean_over_seeds(held_out: pd.DataFrame, groups: pd.Series) -> pd.DataFrame:
    scores = {
        key: score_predictions(part)
        | {
            "repositories": len(part),
            "days": part[GROUP].nunique(),
            "high": int((part[TARGET] == HIGH).sum()),
        }
        for key, part in held_out.groupby([groups.rename("rows"), "seed"])
    }
    return pd.DataFrame(scores).T.groupby(level=0).mean().rename_axis("rows")


def confusion_table(predictions: pd.DataFrame) -> pd.DataFrame:
    """Actual bands in the rows, predicted bands in the columns."""
    counts = count_confusions(predictions[TARGET], predictions["predicted"])
    return pd.DataFrame(counts, index=pd.Index(BANDS, name="actual"), columns=list(BANDS))


def near_limits(predictions: pd.DataFrame) -> pd.DataFrame:
    """For every kind of error between neighbouring bands, count those close to the limit.

    With several repetitions, counts are means per repetition.
    """
    table = {}
    for (lower, upper), limit in LIMITS.items():
        is_near = predictions["stars"].between(limit / NEAR_FACTOR, limit * NEAR_FACTOR)
        for actual, predicted in ((lower, upper), (upper, lower)):
            cell = (predictions[TARGET] == actual) & (predictions["predicted"] == predicted)
            in_band = predictions[TARGET] == actual
            table[f"{actual} predicted as {predicted}"] = {
                "limit": limit,
                "errors": cell.sum() / _n_repetitions(predictions),
                "errors_near_limit_percent": 100 * is_near[cell].mean(),
                "all_in_band_near_limit_percent": 100 * is_near[in_band].mean(),
            }
    return pd.DataFrame(table).T.rename_axis("error")


def high_band_errors(predictions: pd.DataFrame) -> pd.DataFrame:
    """Compare found, missed and falsely flagged high repositories by their typical values.

    With several repetitions, ``repositories`` is the mean per repetition.
    """
    is_high, flagged = predictions[TARGET] == HIGH, predictions["predicted"] == HIGH
    kinds = {
        "true positive (high, found)": is_high & flagged,
        "false negative (high, missed)": is_high & ~flagged,
        "false positive (not high, flagged)": ~is_high & flagged,
    }
    table = pd.DataFrame({name: _typical(predictions[rows]) for name, rows in kinds.items()}).T
    return table.assign(repositories=table["repositories"] / _n_repetitions(predictions))


def _n_repetitions(predictions: pd.DataFrame) -> int:
    return predictions["seed"].nunique() if "seed" in predictions else 1


def _typical(rows: pd.DataFrame) -> dict[str, float]:
    return {
        "repositories": len(rows),
        "median_stars": rows["stars"].median(),
        **{f"median_{name}": rows[name].median() for name in NUMERIC_PREDICTORS},
        "organization_percent": 100 * (rows["owner_type"] == "Organization").mean(),
        "homepage_percent": 100 * rows["has_homepage"].astype(bool).mean(),
        "no_license_percent": 100 * (rows["license"] == "No license").mean(),
        **{f"actual_{band}_percent": 100 * (rows[TARGET] == band).mean() for band in BANDS},
    }


def _write(table: pd.DataFrame, name: str) -> None:
    table.to_csv(config.TABLES_DIR / f"{name}.csv", lineterminator="\n")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "")
