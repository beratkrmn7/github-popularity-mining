"""Every number in the collection log must come from the files of the run."""

from __future__ import annotations

import json

import pytest

from src import collection_log, config
from src.collect import RunPaths, append_request
from src.github_client import RequestLogEntry

pytestmark = pytest.mark.integration

METADATA = {
    "endpoint": "https://api.github.com/search/repositories",
    "api_version": "2026-03-10",
    "query_template": "is:public created:<day>",
    "results_per_page": 100,
    "max_searches_per_minute": 25,
    "seed": 42,
    "drawn_days": ["2020-10-06", "2021-09-16", "2022-04-23"],
    "stopping_rule": {"min_records": 5000, "min_high": 150, "max_days": 60},
    "software": {"python": "3.12.2", "requests": "2.34.2", "system": "Windows"},
    "raw_table": {"file": "repositories_raw.csv", "rows": 1239, "sha256": "abc123"},
    "sample": {
        "distinct_repositories": 1234,
        "bands": {"low": 1000, "medium": 200, "high": 34},
        "below_star_floor": 0,
        "days_collected": 2,
        "quota_met": False,
    },
    "days": [
        {
            "day": "2020-10-06",
            "time_ranges": 1,
            "pages": 7,
            "total_count": 640,
            "rows": 641,
            "repeated": 2,
            "missing": 1,
            "incomplete_results": False,
            "high": 20,
        },
        {
            "day": "2021-09-16",
            "time_ranges": 2,
            "pages": 6,
            "total_count": 598,
            "rows": 598,
            "repeated": 0,
            "missing": 0,
            "incomplete_results": True,
            "high": 14,
        },
    ],
}


@pytest.fixture
def run_files(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "RAW_DIR", tmp_path)
    paths = RunPaths(tmp_path)
    paths.metadata.write_text(json.dumps(METADATA), encoding="utf-8")
    entries = [
        RequestLogEntry("2026-12-24T15:00:00+00:00", "q", 1, 1, "ok", 200, 640, False, 100, 29),
        RequestLogEntry("2026-12-24T15:00:05+00:00", "q", 2, 1, "Timeout"),
        RequestLogEntry("2026-12-24T15:01:10+00:00", "q", 2, 2, "ok", 200, 640, False, 100, 28),
    ]
    for entry in entries:
        append_request(paths.request_log, entry)
    return paths


def test_log_reports_counts_dates_errors_and_the_checksum(run_files):
    text = collection_log.render(run_files)

    assert "| Rows received | 1,239 |" in text
    assert "| Distinct repositories with 10+ stars | 1,234 |" in text
    assert "Attempts that failed or returned incomplete results: 1 of 3." in text
    assert "The largest day had 640 matches" in text
    assert "| high | 34 | 2.8% |" in text
    assert "2026-12-24T15:00:00+00:00" in text and "2026-12-24T15:01:10+00:00" in text
    assert "| `ok` | 2 |" in text and "| `Timeout` | 1 |" in text
    assert "abc123" in text
    assert "| 2 | 2021-09-16 | 2 | 6 | 598 | 598 | 0 | 0 | yes | 14 |" in text


def test_log_says_so_when_the_quota_was_missed(run_files):
    assert "**not met**" in collection_log.render(run_files)


def test_main_writes_the_log_file(run_files, tmp_path, monkeypatch):
    target = tmp_path / "docs" / "COLLECTION_LOG.md"
    monkeypatch.setattr(collection_log, "LOG_PATH", target)
    collection_log.main()

    assert target.read_text(encoding="utf-8") == collection_log.render(run_files)
