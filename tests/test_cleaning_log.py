"""Checks on the generated cleaning log."""

from __future__ import annotations

import pandas as pd
import pytest

from src import cleaning_log
from src.clean import clean, read_raw
from src.prepare import CLEAN_TABLE, RAW_TABLE
from src.records import FIELD_NAMES

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def text() -> str:
    table = pd.read_csv(CLEAN_TABLE, keep_default_na=False)
    return cleaning_log.render(read_raw(RAW_TABLE), table)


def test_stored_log_matches_the_data(text):
    assert cleaning_log.LOG_PATH.read_text(encoding="utf-8") == text


def test_every_raw_column_has_an_outcome():
    assert tuple(cleaning_log.OUTCOMES) == FIELD_NAMES


def test_row_counts_add_up_when_rows_are_removed(make_raw):
    raw = pd.concat([make_raw(repo_id=1), make_raw(repo_id=1), make_raw(repo_id=2, stars=9)])

    section = cleaning_log._row_counts(raw, clean(raw))

    assert "| Exact duplicates (same `repo_id`) | 1 | 2 |" in section
    assert "| Fewer than 10 stars, outside the population | 1 | 1 |" in section
