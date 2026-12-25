"""Apply the chosen model once to the 12 test days and store its predictions.

The rules are in docs/PROPOSAL.md, Amendment 3. The script refuses to run if the choice of the
model is not committed, if data or pipeline code have changed since the choice, or if stored
predictions exist. Every test number is computed later from the stored file. Run from the project
root:

    python -m src.final_test
"""

from __future__ import annotations

import json
import subprocess  # nosec B404
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from src import config
from src.compare import SELECTED_MODEL
from src.modelling import build_model, fit, load_test_rows, load_training_rows, predict
from src.provenance import fingerprint

TEST_PREDICTIONS = config.PROCESSED_DIR / "test_predictions.csv"
TEST_RUN = config.PROJECT_ROOT / "reports" / "model" / "test_run.json"
MUST_BE_COMMITTED = ("src", "reports/model/selected_model.json", "data/processed")


class TestNotAllowedError(RuntimeError):
    """The test set must not be used now."""

    __test__ = False  # not a test class, although its name starts with "Test"


def main() -> None:
    require_first_run(TEST_PREDICTIONS, TEST_RUN)
    commit = require_committed(config.PROJECT_ROOT)
    choice = json.loads(SELECTED_MODEL.read_text(encoding="utf-8"))
    require_same_pipeline(choice["made_with"], fingerprint())
    predictions = predict_test(choice, load_training_rows(), load_test_rows())
    predictions.to_csv(TEST_PREDICTIONS, index=False, lineterminator="\n")
    run = {
        "run_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "commit_with_the_choice": commit,
        "model": choice["model"],
        "params": choice["params"],
        "test_rows": len(predictions),
    }
    TEST_RUN.write_text(json.dumps(run, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(run, indent=2))


def predict_test(choice: dict, train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    """Fit the chosen model on all training rows and predict the test rows."""
    shared_days = set(train["created_day"]) & set(test["created_day"])
    if shared_days:
        raise TestNotAllowedError(f"Days on both sides of the split: {sorted(shared_days)}.")
    model = fit(build_model(choice["model"], choice["params"]), train)
    predictions = predict(model, test)
    return predictions.assign(row=test["row"], p_high=predictions["p_high"].round(6))[
        ["row", "predicted", "p_high"]
    ]


def require_first_run(*results: Path) -> None:
    """Stop if the test set has been used before."""
    existing = [path.name for path in results if path.exists()]
    if existing:
        raise TestNotAllowedError(f"The test was already run: {', '.join(existing)} exists.")


def require_same_pipeline(chosen_with: dict[str, str], now: dict[str, str]) -> None:
    """Stop if data, pipeline code or library are not those of the comparison."""
    changed = [name for name in now if chosen_with.get(name) != now[name]]
    if changed:
        raise TestNotAllowedError(f"Changed since the model was chosen: {', '.join(changed)}.")


def require_committed(root: Path) -> str:
    """Stop unless code, data and the chosen model are committed. Return the current commit."""
    tracked = _git(root, "ls-files", "--", MUST_BE_COMMITTED[1])
    changed = _git(root, "status", "--porcelain", "--", *MUST_BE_COMMITTED)
    if not tracked or changed:
        raise TestNotAllowedError(f"Commit the choice of the model first. {changed}".strip())
    return _git(root, "rev-parse", "HEAD")


def _git(root: Path, *arguments: str) -> str:
    command = ["git", "-C", str(root), *arguments]
    result = subprocess.run(command, capture_output=True, text=True, check=True)  # nosec B603
    return result.stdout.strip()


if __name__ == "__main__":
    main()
