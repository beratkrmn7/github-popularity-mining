"""Compare the tuned models with repeated cross-validation and choose one of them.

The rules are in docs/PROPOSAL.md, Amendment 3. Run from the project root, after ``src.tune``:

    python -m src.compare
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any, NamedTuple

import pandas as pd
import sklearn
from joblib import Parallel, delayed

from src import config
from src.features import TARGET
from src.modelling import (
    BASELINES,
    COMPARISON_SEEDS,
    GROUPED,
    MODELS,
    PLAIN,
    build_model,
    fit,
    load_training_rows,
    make_folds,
    predict,
)
from src.prepare import CLEAN_TABLE
from src.scoring import count_confusions, score_predictions
from src.split import BANDS
from src.tune import BEST_SETTINGS, MODEL_DIR

N_WORKERS = 8
ALL, WITHOUT_PUSH = "all", "without days_since_push"
LEAVE_OUT = {ALL: (), WITHOUT_PUSH: ("days_since_push",)}
SELECTED_MODEL = MODEL_DIR / "selected_model.json"
FOLD_SCORES = config.TABLES_DIR / "cv_fold_scores.csv"
FOLD_YEARS = config.TABLES_DIR / "cv_fold_years.csv"
CONFUSIONS = config.TABLES_DIR / "cv_confusions.csv"
HELD_OUT = config.PROCESSED_DIR / "held_out_predictions.csv"
RUN_KEYS = ["model", "validation", "predictors", "seed", "fold"]


class Run(NamedTuple):
    """One fit: a model, a way to make folds, a set of predictors, a repetition and a fold."""

    model: str
    validation: str
    predictors: str
    seed: int
    fold: int


def main() -> None:
    rows = load_training_rows()
    settings = {
        name: best["params"]
        for name, best in json.loads(BEST_SETTINGS.read_text(encoding="utf-8")).items()
    }
    predictions = run_all(rows, planned_runs(), settings)
    scores = score_folds(predictions)
    scores.to_csv(FOLD_SCORES, index=False, lineterminator="\n")
    fold_years(rows).to_csv(FOLD_YEARS, index=False, lineterminator="\n")
    main_runs = predictions[
        (predictions["validation"] == GROUPED) & (predictions["predictors"] == ALL)
    ]
    count_errors(main_runs).to_csv(CONFUSIONS, index=False, lineterminator="\n")
    chosen = choose_model(scores)
    held_out = main_runs.loc[main_runs["model"] == chosen, ["seed", "fold", "row", "predicted"]]
    held_out = held_out.assign(p_high=main_runs["p_high"].round(6))
    held_out.sort_values(["seed", "row"]).to_csv(HELD_OUT, index=False, lineterminator="\n")
    _write_choice(chosen, settings[chosen], scores)
    print(main_comparison(scores)[["macro_f1", "ap_high"]])


def planned_runs() -> list[Run]:
    """List every fit: all models in both schemes, and the three models without the last push."""
    everything = [*BASELINES, *MODELS]
    blocks = [(everything, GROUPED, ALL), (everything, PLAIN, ALL), (MODELS, GROUPED, WITHOUT_PUSH)]
    return [
        Run(model, validation, predictors, seed, fold)
        for models, validation, predictors in blocks
        for model in models
        for seed in COMPARISON_SEEDS
        for fold in range(5)
    ]


def run_all(
    rows: pd.DataFrame,
    runs: Iterable[Run],
    settings: dict[str, dict[str, Any]],
    n_workers: int = N_WORKERS,
) -> pd.DataFrame:
    """Fit every run and return the predictions for its held-out fold."""
    folds = {
        (seed, scheme): make_folds(rows, seed, scheme)
        for seed in COMPARISON_SEEDS
        for scheme in (GROUPED, PLAIN)
    }
    parts = Parallel(n_jobs=n_workers)(
        delayed(_predict_fold)(
            rows, *folds[run.seed, run.validation][run.fold], run, settings.get(run.model)
        )
        for run in runs
    )
    return pd.concat(parts, ignore_index=True)


def _predict_fold(
    rows: pd.DataFrame, train: Any, held_out: Any, run: Run, params: dict[str, Any] | None
) -> pd.DataFrame:
    model = build_model(run.model, params, LEAVE_OUT[run.predictors])
    fit(model, rows.iloc[train])
    target = rows.iloc[held_out]
    return predict(model, target).assign(
        **run._asdict(), row=target["row"], **{TARGET: target[TARGET]}
    )


def score_folds(predictions: pd.DataFrame) -> pd.DataFrame:
    """Score every held-out fold on its own."""
    return pd.DataFrame(
        [
            dict(zip(RUN_KEYS, key, strict=True)) | score_predictions(part)
            for key, part in predictions.groupby(RUN_KEYS, sort=False)
        ]
    )


def main_comparison(scores: pd.DataFrame) -> pd.DataFrame:
    """Mean scores over the 15 folds that keep days together, with all predictors."""
    rows = scores[(scores["validation"] == GROUPED) & (scores["predictors"] == ALL)]
    return rows.drop(columns=["validation", "predictors", "seed", "fold"]).groupby("model").mean()


def choose_model(scores: pd.DataFrame) -> str:
    """Return the model with the highest mean macro F1. Baselines are not candidates."""
    return str(main_comparison(scores).loc[list(MODELS), "macro_f1"].idxmax())


def count_errors(predictions: pd.DataFrame) -> pd.DataFrame:
    """Count actual against predicted bands for each model, over all three repetitions."""
    counts = {
        model: pd.DataFrame(
            count_confusions(part[TARGET], part["predicted"]), index=BANDS, columns=BANDS
        )
        for model, part in predictions.groupby("model", sort=False)
    }
    return pd.concat(counts, names=["model", "actual"]).reset_index()


def fold_years(rows: pd.DataFrame) -> pd.DataFrame:
    """Count the days of every creation year in each held-out fold of the grouped folds."""
    parts = [
        {"seed": seed, "fold": fold, "year": day[:4]}
        for seed in COMPARISON_SEEDS
        for fold, (_, held_out) in enumerate(make_folds(rows, seed))
        for day in rows.iloc[held_out]["created_day"].unique()
    ]
    years = pd.DataFrame(parts)
    return pd.crosstab([years["seed"], years["fold"]], years["year"]).reset_index()


def _write_choice(chosen: str, params: dict[str, Any], scores: pd.DataFrame) -> None:
    means = main_comparison(scores)["macro_f1"]
    choice = {
        "model": chosen,
        "params": params,
        "rule": "highest mean macro F1 over 5 folds x 3 repetitions, grouped by day",
        "mean_macro_f1": {name: round(float(means[name]), 6) for name in [*BASELINES, *MODELS]},
        "comparison_seeds": list(COMPARISON_SEEDS),
        "training_data_sha256": _sha256(CLEAN_TABLE),
        "scikit_learn": sklearn.__version__,
    }
    text = json.dumps(choice, indent=2) + "\n"
    SELECTED_MODEL.write_text(text, encoding="utf-8", newline="\n")


def _sha256(path: Path) -> str:
    """Hash a text file with Unix line ends, so that the result does not depend on the system."""
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


if __name__ == "__main__":
    main()
