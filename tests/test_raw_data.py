"""Checks on the stored raw data: integrity, sampling plan, and no names or free text."""

from __future__ import annotations

import csv
import hashlib
import json
import re
from pathlib import Path

import pytest

from src import collection_log, config
from src.collect import RunPaths, release_table
from src.records import FIELD_NAMES
from src.sampling import draw_days

pytestmark = pytest.mark.integration

PATHS = RunPaths(config.RAW_DIR)
# The table with the GitHub IDs stays on my computer, so other copies of the project skip its test
ORIGINAL = config.PROJECT_ROOT / "data" / "private" / "repositories_raw.csv"
REFERENCE = json.loads(
    (Path(__file__).parent / "reference_values.json").read_text(encoding="utf-8")
)
WHOLE_NUMBER = r"\d+"
BOOLEAN = r"True|False"
API_TIME = r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z"

# Every column holds numbers, times, booleans or values from an official list, and nothing else.
PATTERNS = {
    "repo_id": WHOLE_NUMBER,
    "created_at": API_TIME,
    "pushed_at": rf"({API_TIME})?",
    "size_kb": WHOLE_NUMBER,
    "n_topics": WHOLE_NUMBER,
    "description_length": WHOLE_NUMBER,
    "has_homepage": BOOLEAN,
    "has_wiki": BOOLEAN,
    "archived": BOOLEAN,
    "stars": WHOLE_NUMBER,
    "forks": WHOLE_NUMBER,
    "open_issues": WHOLE_NUMBER,
    "collected_at": r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\+00:00",
    "query": rf"is:public stars:>=10 created:{API_TIME}\.\.{API_TIME}",
}
OFFICIAL_VALUES = {
    "language": frozenset({"", *REFERENCE["languages"]}),
    "license_spdx": frozenset({"", "NOASSERTION", *REFERENCE["spdx_licenses"]}),
    "owner_type": frozenset({"User", "Organization"}),
}


def is_allowed(column: str, value: str) -> bool:
    if column in OFFICIAL_VALUES:
        return value in OFFICIAL_VALUES[column]
    return re.fullmatch(PATTERNS[column], value) is not None


@pytest.fixture(scope="module")
def rows() -> list[dict[str, str]]:
    with PATHS.raw_table.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


@pytest.fixture(scope="module")
def metadata() -> dict:
    return json.loads(PATHS.metadata.read_text(encoding="utf-8"))


def test_only_the_agreed_columns_exist(rows):
    assert tuple(rows[0]) == FIELD_NAMES
    assert {*PATTERNS, *OFFICIAL_VALUES} == set(FIELD_NAMES)


@pytest.mark.parametrize("column", FIELD_NAMES)
def test_column_holds_only_allowed_values(rows, column):
    assert {row[column] for row in rows if not is_allowed(column, row[column])} == set()


@pytest.mark.parametrize("text", ["octocat", "octocat/hello-world", "A small tool for work"])
def test_a_name_or_a_description_would_be_noticed_in_any_column(text):
    assert not any(is_allowed(column, text) for column in FIELD_NAMES)


@pytest.mark.parametrize("path", [PATHS.raw_table, PATHS.request_log, PATHS.metadata])
def test_no_token_or_link_to_a_repository_is_stored(path):
    text = path.read_text(encoding="utf-8")

    assert not re.search(r"gh[pousr]_\w{20}|github_pat_|Bearer|github\.com/(?!search/)", text)


def test_checksum_and_counts_match_the_metadata(rows, metadata):
    digest = hashlib.sha256(PATHS.raw_table.read_bytes()).hexdigest()
    days, sample = metadata["days"], metadata["sample"]

    assert digest == metadata["raw_table"]["sha256"]
    assert len(rows) == metadata["raw_table"]["rows"]
    assert sum(day["repositories"] for day in days) == sample["distinct_repositories"]
    assert sum(day["high"] for day in days) == sample["bands"]["high"]


def test_all_sixty_days_are_present_in_the_drawn_order(rows):
    collected = list(dict.fromkeys(row["created_at"][:10] for row in rows))

    assert collected == [str(day) for day in draw_days(config.SAMPLED_DAYS, config.RANDOM_STATE)]


def test_every_row_was_created_inside_its_query_range(rows):
    for row in rows:
        first, last = row["query"].split("created:")[1].split("..")
        assert first <= row["created_at"] <= last


def test_no_repository_appears_twice(rows):
    assert len({row["repo_id"] for row in rows}) == len(rows)


def test_first_fourteen_days_are_unchanged_since_the_original_run(metadata):
    collection_log.check_first_days(PATHS.raw_table.read_bytes(), metadata["days"])


def test_repository_ids_are_local_keys(rows):
    assert [row["repo_id"] for row in rows] == [str(key) for key in range(1, len(rows) + 1)]


@pytest.mark.skipif(not ORIGINAL.exists(), reason="the original raw table is not in Git")
def test_stored_table_is_the_original_with_local_keys(metadata):
    original = ORIGINAL.read_bytes()

    assert hashlib.sha256(original).hexdigest() == metadata["raw_table"]["source_sha256"]
    assert release_table(original) == PATHS.raw_table.read_bytes()
    collection_log.check_first_days(original, metadata["days"])
