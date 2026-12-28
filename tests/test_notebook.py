"""Checks that the stored notebooks were run from top to bottom and match the stored data."""

from __future__ import annotations

import re

import nbformat
import pandas as pd
import pytest

from src import config, features
from src.describe import describe, outlier_counts
from src.inference import compare_owner_types
from src.prepare import CLEAN_TABLE
from src.split import TRAIN

pytestmark = pytest.mark.integration

COUNTS = ("stars", "forks", "open_issues")
NOTEBOOKS = sorted((config.PROJECT_ROOT / "notebooks").glob("*.ipynb"))


@pytest.fixture(scope="module", params=NOTEBOOKS, ids=lambda path: path.stem)
def code_cells(request) -> list:
    notebook = nbformat.read(request.param, as_version=4)
    return [cell for cell in notebook.cells if cell.cell_type == "code"]


@pytest.fixture(scope="module")
def table() -> pd.DataFrame:
    return pd.read_csv(CLEAN_TABLE, keep_default_na=False)


def test_notebook_was_run_in_order_without_errors(code_cells):
    assert [cell.execution_count for cell in code_cells] == list(range(1, len(code_cells) + 1))
    kinds = {output.output_type for cell in code_cells for output in cell.outputs}
    assert "error" not in kinds


def test_notebook_shows_no_warning_and_no_local_path(code_cells):
    texts = [str(output) for cell in code_cells for output in cell.outputs]

    assert not any(re.search(r"Warning|[A-Z]:\\|/home/|/Users/", text) for text in texts)


def test_stored_descriptive_statistics_match_the_data(table):
    stored = pd.read_csv(config.TABLES_DIR / "descriptives_all.csv", index_col=0)
    columns = [*features.NUMERIC_PREDICTORS, *COUNTS]

    pd.testing.assert_frame_equal(stored, describe(table[columns]))


def test_stored_skewness_and_correlations_match_the_data(table):
    train = table[table["split"] == TRAIN]
    predictors = list(features.NUMERIC_PREDICTORS)
    skewness = pd.read_csv(config.TABLES_DIR / "skewness.csv", index_col=0)
    correlations = pd.read_csv(config.TABLES_DIR / "spearman_training_days.csv", index_col=0)

    assert skewness["original"].to_dict() == pytest.approx(train[predictors].skew().to_dict())
    pd.testing.assert_frame_equal(correlations, train[[*predictors, *COUNTS]].corr("spearman"))


def test_stored_outlier_counts_match_the_data(table):
    stored = pd.read_csv(config.TABLES_DIR / "outliers.csv", index_col=0)
    columns = [*features.NUMERIC_PREDICTORS, *COUNTS]

    expected = outlier_counts(table[columns])

    pd.testing.assert_frame_equal(
        stored.loc[columns, ["n_low", "n_high"]], expected[["n_low", "n_high"]]
    )


@pytest.mark.parametrize("name", ["all repositories", "without empty-like", "training days only"])
def test_stored_comparison_and_intervals_match_the_data(table, name):
    stored = pd.read_csv(config.TABLES_DIR / "owner_type_comparison.csv", index_col=0)[name]
    rows = {
        "all repositories": table,
        "without empty-like": table[~table["is_empty_like"]],
        "training days only": table[table["split"] == "train"],
    }[name]

    assert stored.astype(float).to_dict() == pytest.approx(compare_owner_types(rows).to_dict())
