"""Training time of each model and permutation importance of the chosen model.

The rules are in docs/PROPOSAL.md, Amendment 3. Run from the project root, after ``src.compare``
and while nothing else is running:

    python -m src.explain
"""

from __future__ import annotations

import json
import time
from typing import Any

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.inspection import permutation_importance

from src import config
from src.compare import SELECTED_MODEL
from src.features import PREDICTORS, TARGET
from src.modelling import COMPARISON_SEEDS, MODELS, build_model, fit, load_training_rows, make_folds
from src.tune import BEST_SETTINGS

N_WORKERS = 8
N_TIMED_FITS = 5
N_SHUFFLES = 10
TRAINING_TIME = config.TABLES_DIR / "training_time.csv"
IMPORTANCE = config.TABLES_DIR / "permutation_importance.csv"


def main() -> None:
    rows = load_training_rows()
    settings = json.loads(BEST_SETTINGS.read_text(encoding="utf-8"))
    times = pd.DataFrame({name: time_fits(rows, name, settings[name]["params"]) for name in MODELS})
    times.T.rename_axis("model").to_csv(TRAINING_TIME, lineterminator="\n")
    chosen = json.loads(SELECTED_MODEL.read_text(encoding="utf-8"))
    importance = importance_by_fold(rows, chosen["model"], chosen["params"])
    importance.to_csv(IMPORTANCE, index=False, lineterminator="\n")
    print(times.T, importance.groupby("predictor")["drop_in_macro_f1"].mean(), sep="\n\n")


def time_fits(rows: pd.DataFrame, name: str, params: dict[str, Any]) -> dict[str, float]:
    """Fit a model several times on the first training fold and time it."""
    train = rows.iloc[make_folds(rows, COMPARISON_SEEDS[0])[0][0]]
    seconds = []
    for _ in range(N_TIMED_FITS):
        model = build_model(name, params)
        if "n_jobs" in model[-1].get_params():
            model[-1].set_params(n_jobs=-1)
        start = time.perf_counter()
        fit(model, train)
        seconds.append(time.perf_counter() - start)
    return {"rows": len(train), "median_s": np.median(seconds), "max_s": max(seconds)}


def importance_by_fold(
    rows: pd.DataFrame,
    name: str,
    params: dict[str, Any],
    n_shuffles: int = N_SHUFFLES,
    n_workers: int = N_WORKERS,
) -> pd.DataFrame:
    """Shuffle one raw column at a time in every held-out fold and record the drop in macro F1."""
    parts = Parallel(n_jobs=n_workers)(
        delayed(_importance_in_fold)(rows, train, held_out, name, params, (seed, fold), n_shuffles)
        for seed in COMPARISON_SEEDS
        for fold, (train, held_out) in enumerate(make_folds(rows, seed))
    )
    return pd.concat(parts, ignore_index=True)


def _importance_in_fold(
    rows: pd.DataFrame,
    train: np.ndarray,
    held_out: np.ndarray,
    name: str,
    params: dict[str, Any],
    run: tuple[int, int],
    n_shuffles: int,
) -> pd.DataFrame:
    model = fit(build_model(name, params), rows.iloc[train])
    target = rows.iloc[held_out]
    result = permutation_importance(
        model,
        target[list(PREDICTORS)],
        target[TARGET],
        scoring="f1_macro",
        n_repeats=n_shuffles,
        random_state=config.RANDOM_STATE,
    )
    seed, fold = run
    return pd.DataFrame(
        {
            "seed": seed,
            "fold": fold,
            "predictor": list(PREDICTORS),
            "drop_in_macro_f1": result.importances_mean,
        }
    )


if __name__ == "__main__":
    main()
