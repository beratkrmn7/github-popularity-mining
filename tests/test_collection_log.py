"""Every number in the collection log must come from the files of the run."""

from __future__ import annotations

import hashlib
import json

import pytest

from src import collection_log, config
from src.collect import RunPaths, append_request
from src.github_client import RequestLogEntry

pytestmark = pytest.mark.integration

FIRST_DAY, SECOND_DAY = "2020-10-06", "2022-08-18"
HEADER, FIRST_ROWS, SECOND_ROWS = b"repo_id,stars\n", b"1,50\n2,1000\n", b"3,12\n4,9\n"


def day_summary(day: str, repositories: int, high: int, **overrides) -> dict:
    summary = {
        "day": day,
        "time_ranges": 1,
        "pages": 1,
        "total_count": 2,
        "rows": 2,
        "repeated": 0,
        "missing": 0,
        "repositories": repositories,
        "high": high,
    }
    return {**summary, **overrides}


METADATA = {
    "endpoint": "https://api.github.com/search/repositories",
    "api_version": "2026-03-10",
    "query_template": "is:public created:<day>",
    "results_per_page": 100,
    "max_searches_per_minute": 25,
    "seed": 42,
    "drawn_days": [FIRST_DAY, SECOND_DAY],
    "software": {"python": "3.12.2", "requests": "2.34.2", "system": "Windows"},
    "raw_table": {"file": "repositories_raw.csv", "rows": 4, "sha256": "abc123"},
    "sample": {
        "days_collected": 2,
        "distinct_repositories": 3,
        "bands": {"low": 2, "medium": 0, "high": 1},
        "below_star_floor": [{"day": SECOND_DAY, "stars": 9}],
    },
    "days": [day_summary(FIRST_DAY, 2, 1), day_summary(SECOND_DAY, 1, 0)],
}


@pytest.fixture
def run_files(tmp_path, monkeypatch):
    """A two-day run in which only the first day predates the amendment."""
    monkeypatch.setattr(config, "RAW_DIR", tmp_path)
    monkeypatch.setattr(collection_log, "DAYS_BEFORE_AMENDMENT", 1)
    digest = hashlib.sha256(HEADER + FIRST_ROWS).hexdigest()
    monkeypatch.setattr(collection_log, "TABLE_BEFORE_AMENDMENT", digest)
    paths = RunPaths(tmp_path)
    paths.metadata.write_text(json.dumps(METADATA), encoding="utf-8")
    paths.raw_table.write_bytes(HEADER + FIRST_ROWS + SECOND_ROWS)
    first, second = f"created:{FIRST_DAY}T00:00:00Z", f"created:{SECOND_DAY}T00:00:00Z"
    for entry in (
        RequestLogEntry("2026-12-24T15:00:00+00:00", first, 1, 1, "ok", 200, 2, False, 2, 29),
        RequestLogEntry("2026-12-24T16:00:00+00:00", second, 1, 1, "Timeout"),
        RequestLogEntry("2026-12-24T16:00:07+00:00", second, 1, 2, "ok", 200, 2, False, 2, 28),
    ):
        append_request(paths.request_log, entry)
    return paths


def test_summary_reports_counts_checksum_and_both_collection_periods(run_files):
    text = collection_log.render(run_files)

    assert "| Rows received | 4 |" in text
    assert "| Distinct repositories with 10+ stars | 3 |" in text
    assert "abc123" in text
    assert "2026-12-24 15:00:00 to 2026-12-24 15:00:00" in text
    assert "2026-12-24 16:00:00 to 2026-12-24 16:00:07" in text


def test_requests_section_counts_every_outcome(run_files):
    text = collection_log.render(run_files)

    assert "| `ok` | 2 |" in text and "| `Timeout` | 1 |" in text
    assert "Attempts that failed or returned incomplete results: 1 of 3." in text


def test_counts_are_shown_by_band_year_and_day(run_files):
    text = collection_log.render(run_files)

    assert "| high | 1 | 33.3% |" in text
    assert "| 2020 | 1 | 2 | 1 | 50.0% |" in text
    assert "| 2022 | 1 | 1 | 0 | 0.0% |" in text
    assert "| All | 2 | 3 | 1 | 33.3% |" in text
    assert f"| 2 | {SECOND_DAY} | 1 | 1 | 2 | 2 | 0 | 0 | 1 | 0 |" in text


def test_years_without_a_sampled_day_are_named(run_files):
    text = collection_log.render(run_files)

    assert "Years without a sampled day: **2019, 2021, 2023, 2024, 2025**." in text


def test_full_coverage_is_reported_as_none():
    days = [day_summary(f"{year}-05-05", 1, 0) for year in range(2019, 2026)]

    assert "Years without a sampled day: none." in collection_log.by_year(days)


def test_rows_below_the_star_floor_are_listed_with_the_reason(run_files):
    text = collection_log.render(run_files)

    assert f"| {SECOND_DAY} | 9 |" in text
    assert "0 of the first 2 rows" in text
    assert "stay in the raw table" in text


def test_day_clusters_are_listed_as_a_limitation(run_files):
    text = collection_log.render(run_files)

    assert "2 clusters" in text
    assert "cluster bootstrap" in text and "StratifiedGroupKFold" in text


def test_log_names_the_original_table_if_the_ids_were_replaced(run_files):
    assert "GitHub IDs" not in collection_log.render(run_files)
    raw_table = {**METADATA["raw_table"], "source_sha256": "def456"}
    run_files.metadata.write_text(json.dumps({**METADATA, "raw_table": raw_table}), "utf-8")

    text = collection_log.render(run_files)

    assert "| SHA-256 of the original with GitHub IDs | `def456` |" in text
    assert "replaced by local keys" in text


def test_log_confirms_that_the_first_days_are_unchanged(run_files):
    assert "The first 2 rows are byte-identical" in collection_log.render(run_files)


def test_log_is_not_written_if_the_first_days_have_changed(run_files):
    run_files.raw_table.write_bytes(HEADER + b"1,51\n2,1000\n" + SECOND_ROWS)

    with pytest.raises(ValueError, match="differ"):
        collection_log.render(run_files)


def test_main_writes_the_log_file(run_files, tmp_path, monkeypatch):
    target = tmp_path / "docs" / "COLLECTION_LOG.md"
    monkeypatch.setattr(collection_log, "LOG_PATH", target)
    collection_log.main()

    assert target.read_text(encoding="utf-8") == collection_log.render(run_files)
