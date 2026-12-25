"""Search the settings of each model on the training days (docs/PROPOSAL.md, Amendment 3).

Run from the project root:

    python -m src.tune
"""

from __future__ import annotations

import json
from typing import Any

import pandas as pd
from sklearn.model_selection import GridSearchCV

from src import config
from src.features import PREDICTORS, TARGET
from src.modelling import (
    BALANCED,
    CLASS_WEIGHTS,
    MODELS,
    SEARCH_SEED,
    build_model,
    load_training_rows,
    make_folds,
)

N_WORKERS = 8
MODEL_DIR = config.PROJECT_ROOT / "reports" / "model"
BEST_SETTINGS = MODEL_DIR / "best_settings.json"
SEARCH_RESULTS = config.TABLES_DIR / "search_results.csv"


def main() -> None:
    rows = load_training_rows()
    searches = {name: search(name, rows) for name in MODELS}
    results = pd.concat([summarise(name, found) for name, found in searches.items()])
    results.to_csv(SEARCH_RESULTS, index=False, lineterminator="\n")
    best = {name: best_settings(name, found) for name, found in searches.items()}
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    BEST_SETTINGS.write_text(json.dumps(best, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(best, indent=2))


def search(name: str, rows: pd.DataFrame, n_workers: int = N_WORKERS) -> GridSearchCV:
    """Try every combination of the grid with folds that keep days together."""
    grid = {f"model__{setting}": list(values) for setting, values in MODELS[name].grid.items()}
    found = GridSearchCV(
        build_model(name),
        grid,
        scoring="f1_macro",
        cv=make_folds(rows, SEARCH_SEED, BALANCED),
        refit=False,
        n_jobs=n_workers,
        error_score="raise",
    )
    return found.fit(rows[list(PREDICTORS)], rows[TARGET])


def summarise(name: str, found: GridSearchCV) -> pd.DataFrame:
    """List every combination with its mean macro F1 and the spread over the folds."""
    results = found.cv_results_
    folds = pd.DataFrame({fold: results[f"split{fold}_test_score"] for fold in range(5)})
    return pd.DataFrame(
        {
            "model": name,
            "settings": [json.dumps(_plain(params)) for params in results["params"]],
            "macro_f1_mean": folds.mean(axis=1),
            "macro_f1_sd": folds.std(axis=1, ddof=1),
            "rank": results["rank_test_score"],
        }
    ).sort_values("rank")


def best_settings(name: str, found: GridSearchCV) -> dict[str, Any]:
    """Return the best combination and the settings whose best value is an end of the grid.

    A setting with only two values always lies at an end. ``class_weight`` has no order.
    """
    params = _plain(found.best_params_)
    grid = MODELS[name].grid
    at_edge = [
        setting
        for setting, values in grid.items()
        if values != CLASS_WEIGHTS and params[setting] in (values[0], values[-1])
    ]
    return {"params": params, "macro_f1": found.best_score_, "at_edge_of_grid": at_edge}


def _plain(params: dict[str, Any]) -> dict[str, Any]:
    return {name.removeprefix("model__"): value for name, value in params.items()}


if __name__ == "__main__":
    main()
