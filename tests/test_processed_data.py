"""Checks on the stored analysis table and the stored list of days."""

from __future__ import annotations

import pandas as pd
import pytest

from src.clean import COLUMNS, clean, read_raw
from src.prepare import CLEAN_TABLE, RAW_TABLE, SPLIT_DAYS
from src.split import TEST, TRAIN, add_split, days_by_split

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def table() -> pd.DataFrame:
    return pd.read_csv(CLEAN_TABLE, keep_default_na=False)


@pytest.fixture(scope="module")
def days() -> pd.DataFrame:
    return pd.read_csv(SPLIT_DAYS)


@pytest.fixture(scope="module")
def rebuilt() -> pd.DataFrame:
    return add_split(clean(read_raw(RAW_TABLE)))


def test_stored_table_is_what_the_code_produces(table, rebuilt):
    pd.testing.assert_frame_equal(table, rebuilt, check_dtype=False)


def test_stored_days_are_what_the_code_produces(days, rebuilt):
    pd.testing.assert_frame_equal(days, days_by_split(rebuilt), check_dtype=False)


def test_only_the_row_below_ten_stars_is_missing(table):
    raw = read_raw(RAW_TABLE)

    assert len(raw) - len(table) == (raw["stars"] < 10).sum() == 1


def test_no_identifier_is_stored(table):
    assert tuple(table.columns) == (*COLUMNS, "split")


def test_no_day_is_on_both_sides(days):
    assert len(days) == days["created_day"].nunique() == 60
    assert days["split"].value_counts().to_dict() == {TRAIN: 48, TEST: 12}


def test_each_day_has_exactly_one_age(table):
    assert table["age_days"].nunique() == 60
    assert (table.groupby("created_day")["age_days"].nunique() == 1).all()


def test_no_cell_is_empty(table):
    assert not (table == "").to_numpy().any()
    assert not table.isna().to_numpy().any()
