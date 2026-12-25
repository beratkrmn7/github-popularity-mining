"""Compare the tuned models with repeated cross-validation and choose one of them.

The rules are in docs/PROPOSAL.md, Amendments 3 and 4. Run from the project root, after
``src.tune``:

    python -m src.compare
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from typing import Any, NamedTuple

import pandas as pd
from joblib import Parallel, delayed

from src import config
from src.features import TARGET
from src.modelling import (
    BALANCED,
    BASELINES,
    COMPARISON_SEEDS,
    GROUPED,
    MODELS,
    PLAIN,
    SEARCH_SEED,
    build_model,
    fit,
    load_training_rows,
    make_folds,
    predict,
)
from src.provenance import fingerprint
from src.scoring import HIGH, count_confusions, score_predictions
from src.split import BANDS
from src.tune import BEST_SETTINGS, MODEL_DIR

N_WORKERS = 8
ALL, WITHOUT_PUSH = "all", "without days_since_push"
LEAVE_OUT = {ALL: (), WITHOUT_PUSH: ("days_since_push",)}
SELECTED_MODEL = MODEL_DIR / "selected_model.json"
FOLD_SCORES = config.TABLES_DIR / "cv_fold_scores.csv"
FOLDS = config.TABLES_DIR / "cv_folds.csv"
CONFUSIONS = config.TABLES_DIR / "cv_confusions.csv"
HELD_OUT = config.PROCESSED_DIR / "held_out_predictions.csv"
YEARS = range(config.POPULATION_START.year, config.POPULATION_END.year + 1)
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
    describe_folds(rows).to_csv(FOLDS, index=False, lineterminator="\n")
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
    """List every fit: all models in every scheme, and the three models without the last push."""
    everything = [*BASELINES, *MODELS]
    blocks = [
        (everything, GROUPED, ALL, COMPARISON_SEEDS),
        (everything, PLAIN, ALL, COMPARISON_SEEDS),
        (everything, BALANCED, ALL, (SEARCH_SEED,)),
        (MODELS, GROUPED, WITHOUT_PUSH, COMPARISON_SEEDS),
    ]
    return [
        Run(model, validation, predictors, seed, fold)
        for models, validation, predictors, seeds in blocks
        for model in models
        for seed in seeds
        for fold in range(5)
    ]


def run_all(
    rows: pd.DataFrame,
    runs: Iterable[Run],
    settings: dict[str, dict[str, Any]],
    n_workers: int = N_WORKERS,
) -> pd.DataFrame:
    """Fit every run and return the predictions for its held-out fold."""
    runs = list(runs)
    schemes = {(run.seed, run.validation) for run in runs}
    folds = {(seed, scheme): make_folds(rows, seed, scheme) for seed, scheme in schemes}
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


def describe_folds(rows: pd.DataFrame) -> pd.DataFrame:
    """Count days by creation year, repositories and high repositories in each held-out fold."""
    schemes = [(BALANCED, SEARCH_SEED), *((GROUPED, seed) for seed in COMPARISON_SEEDS)]
    return pd.DataFrame(
        [
            {
                "validation": scheme,
                "seed": seed,
                "fold": fold,
                **_describe_fold(rows.iloc[held_out]),
            }
            for scheme, seed in schemes
            for fold, (_, held_out) in enumerate(make_folds(rows, seed, scheme))
        ]
    )


def _describe_fold(rows: pd.DataFrame) -> dict[str, float]:
    years = pd.Series(rows["created_day"].unique()).str[:4].value_counts()
    is_high = rows[TARGET] == HIGH
    counted = {str(year): int(years.get(str(year), 0)) for year in YEARS}
    return {
        **counted,
        "repositories": len(rows),
        "high": int(is_high.sum()),
        "high_percent": 100 * is_high.mean(),
    }


def _write_choice(chosen: str, params: dict[str, Any], scores: pd.DataFrame) -> None:
    means = main_comparison(scores)["macro_f1"]
    choice = {
        "model": chosen,
        "params": params,
        "rule": "highest mean macro F1 over 5 folds x 3 repetitions, grouped by day",
        "mean_macro_f1": {name: round(float(means[name]), 6) for name in [*BASELINES, *MODELS]},
        "comparison_seeds": list(COMPARISON_SEEDS),
        "made_with": fingerprint(),
    }
    text = json.dumps(choice, indent=2) + "\n"
    SELECTED_MODEL.write_text(text, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
