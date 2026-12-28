"""The copy for sharing must hold no ID and no exact time, and must give the same results."""

from __future__ import annotations

import hashlib
import json
import re

import pandas as pd
import pytest

from src import share
from src.clean import read_raw
from src.prepare import CLEAN_TABLE, RAW_TABLE, SPLIT_DAYS

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def raw() -> pd.DataFrame:
    return read_raw(RAW_TABLE)


@pytest.fixture(scope="module")
def stored() -> pd.DataFrame:
    return pd.read_csv(share.SHARED_TABLE, keep_default_na=False)


def test_copy_has_no_id_no_query_and_no_time_of_day(stored):
    text = share.SHARED_TABLE.read_text(encoding="utf-8")

    assert not {"repo_id", "query", "created_at", "pushed_at", "collected_at"} & set(stored)
    assert not re.search(r"\d{2}:\d{2}", text)


def test_stored_copy_is_reproducible(raw, stored):
    pd.testing.assert_frame_equal(share.shared_table(raw), stored, check_dtype=False)


def test_cleaning_the_copy_gives_the_same_analysis_table(stored):
    analysis = pd.read_csv(CLEAN_TABLE, keep_default_na=False).drop(columns="split")

    pd.testing.assert_frame_equal(share.analysis_table(stored), analysis, check_dtype=False)


def test_rebuild_from_the_copy_gives_identical_files(tmp_path):
    share.rebuild(tmp_path)

    for path in (CLEAN_TABLE, SPLIT_DAYS):
        assert (tmp_path / path.name).read_bytes() == path.read_bytes()


def test_metadata_describe_the_stored_files(raw, stored):
    metadata = json.loads(share.SHARED_METADATA.read_text(encoding="utf-8"))
    content = share.SHARED_TABLE.read_bytes()

    assert metadata["sha256"] == hashlib.sha256(content).hexdigest()
    assert metadata["made_from"]["sha256"] == hashlib.sha256(RAW_TABLE.read_bytes()).hexdigest()
    assert metadata == share.describe(raw, stored, content)


def test_copy_is_not_called_anonymous(stored):
    # Most rows stay unique, so the documentation must not promise anonymity
    metadata = json.loads(share.SHARED_METADATA.read_text(encoding="utf-8"))

    assert metadata["anonymous"] is False
    assert metadata["unique_rows_percent"][", ".join(share.COMBINATIONS[-1])] > 90


def test_unique_share_counts_only_rows_without_a_twin():
    table = pd.DataFrame({"day": [1, 1, 2, 2], "stars": [5, 5, 5, 6]})

    assert share.unique_percent(table, ("day", "stars")) == 50
