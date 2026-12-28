"""Collection must be complete, resumable, bounded by the stopping rule, and free of names."""

from __future__ import annotations

import csv
import hashlib
import json
from datetime import UTC, date, datetime, timedelta

import pytest

from src import collect, config
from src.collect import RunPaths, SliceResult, collect_days, collect_slice, run
from src.github_client import AccessBlocked, RequestLogEntry, SearchPage
from src.records import FIELD_NAMES
from src.sampling import TimeSlice
from tests.conftest import START

pytestmark = pytest.mark.integration

DAY_1, DAY_2, DAY_3 = date(2020, 10, 6), date(2021, 9, 16), date(2022, 4, 23)


class FakeClient:
    """Serves repositories from memory in pages of 100, like the search endpoint."""

    def __init__(
        self, items_by_query, fail_on_call=None, failure=None, timed_out=(), reported_totals=None
    ):
        self.calls = []
        self._items = items_by_query
        self._fail_on_call = fail_on_call
        self._failure = failure
        self._timed_out = timed_out
        self._reported_totals = reported_totals or {}

    def search(self, query, page):
        self.calls.append((query, page))
        if len(self.calls) == self._fail_on_call:
            raise self._failure
        items = self._items[query]
        end = page * 100
        return SearchPage(
            total_count=self._reported_totals.get(query, len(items)),
            incomplete_results=query in self._timed_out,
            has_next=end < min(len(items), 1000),
            items=tuple(items[end - 100 : end]),
            received_at=START,
        )


@pytest.fixture
def items(make_item):
    def build(first_id, count, stars=25):
        return [
            make_item(repo_id, stargazers_count=stars)
            for repo_id in range(first_id, first_id + count)
        ]

    return build


def ids(results):
    return [record.repo_id for result in results for record in result.records]


def test_every_page_of_a_day_is_collected_in_order(tmp_path, items):
    whole_day = TimeSlice(DAY_1)
    client = FakeClient({whole_day.query: items(1, 250)})
    (result,) = collect_slice(client, whole_day, tmp_path)

    assert [page for _, page in client.calls] == [1, 2, 3]
    assert ids([result]) == list(range(1, 251))
    assert (result.total_count, result.n_pages) == (250, 3)


def test_a_day_above_1000_results_is_split_until_every_part_fits(tmp_path, items):
    whole_day = TimeSlice(DAY_1)
    morning, afternoon = whole_day.halves()
    early, late = morning.halves()
    client = FakeClient(
        {
            whole_day.query: items(1, 1900),
            morning.query: items(1, 1100),
            early.query: items(1, 600),
            late.query: items(601, 500),
            afternoon.query: items(1101, 800),
        }
    )
    results = collect_slice(client, whole_day, tmp_path)

    assert [result.label for result in results] == [early.label, late.label, afternoon.label]
    assert ids(results) == list(range(1, 1901))
    assert [page for query, page in client.calls if query == whole_day.query] == [1]


def test_a_range_that_stays_incomplete_is_split_and_not_cached(tmp_path, items):
    whole_day = TimeSlice(DAY_1)
    first, second = whole_day.halves()
    pages = {whole_day.query: items(1, 40), first.query: items(1, 60), second.query: items(61, 70)}
    client = FakeClient(pages, timed_out={whole_day.query})

    assert ids(collect_slice(client, whole_day, tmp_path)) == list(range(1, 131))
    assert not (tmp_path / f"{whole_day.label}.json").exists()


def test_an_hour_that_stays_incomplete_stops_the_run_and_is_not_cached(tmp_path, items):
    one_hour = TimeSlice(DAY_1, 5, 6)
    client = FakeClient({one_hour.query: items(1, 3)}, timed_out={one_hour.query})

    with pytest.raises(ValueError, match="cannot be split"):
        collect_slice(client, one_hour, tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_repeated_and_missing_rows_are_counted(tmp_path, items):
    query = TimeSlice(DAY_1).query
    client = FakeClient({query: items(1, 6) + items(6, 1)}, reported_totals={query: 8})
    results = collect_slice(client, TimeSlice(DAY_1), tmp_path)
    summary = collect.describe_day(str(DAY_1), results)

    assert (summary["total_count"], summary["rows"]) == (8, 7)
    assert (summary["repeated"], summary["missing"]) == (1, 2)


def test_completed_ranges_are_not_downloaded_again(tmp_path, items):
    whole_day = TimeSlice(DAY_1)
    first = collect_slice(FakeClient({whole_day.query: items(1, 150)}), whole_day, tmp_path)
    second_client = FakeClient({})

    assert collect_slice(second_client, whole_day, tmp_path) == first
    assert second_client.calls == []


def test_an_interrupted_range_is_started_again_from_its_first_page(tmp_path, items):
    whole_day = TimeSlice(DAY_1)
    pages = {whole_day.query: items(1, 250)}
    with pytest.raises(ConnectionError):
        collect_slice(FakeClient(pages, 2, ConnectionError()), whole_day, tmp_path)
    resumed = FakeClient(pages)

    assert ids(collect_slice(resumed, whole_day, tmp_path)) == list(range(1, 251))
    assert [page for _, page in resumed.calls] == [1, 2, 3]


def test_cache_from_a_different_query_is_refused(tmp_path, items, monkeypatch):
    whole_day = TimeSlice(DAY_1)
    collect_slice(FakeClient({whole_day.query: items(1, 5)}), whole_day, tmp_path)
    monkeypatch.setattr(config, "MIN_STARS", 20)

    with pytest.raises(ValueError, match="different query"):
        collect_slice(FakeClient({}), whole_day, tmp_path)


def test_every_given_day_is_collected_whatever_the_counts_are(tmp_path, items):
    pages = {
        TimeSlice(DAY_1).query: items(1, 900, stars=5000),
        TimeSlice(DAY_2).query: [],
        TimeSlice(DAY_3).query: items(2000, 2),
    }
    results = collect_days(FakeClient(pages), (DAY_1, DAY_2, DAY_3), tmp_path)

    assert [result.day for result in results] == [str(DAY_1), str(DAY_2), str(DAY_3)]
    assert [len(result.records) for result in results] == [900, 0, 2]


def test_rows_below_the_star_floor_stay_in_the_raw_table_but_not_in_the_sample(tmp_path, items):
    paths = RunPaths(tmp_path)
    pages = {TimeSlice(DAY_1).query: items(1, 4) + items(5, 1, stars=9)}
    run(FakeClient(pages), (DAY_1,), paths)
    metadata = json.loads(paths.metadata.read_text(encoding="utf-8"))

    assert metadata["raw_table"]["rows"] == 5
    assert metadata["sample"]["distinct_repositories"] == 4
    assert metadata["sample"]["below_star_floor"] == [{"day": str(DAY_1), "stars": 9}]
    assert (metadata["days"][0]["repositories"], metadata["days"][0]["rows"]) == (4, 5)


def test_release_replaces_only_the_ids_and_keeps_repeats():
    table = b"repo_id,created_at,stars\n900,x,12\n35,y,13\n900,x,12\n"

    released = collect.release_table(table)

    assert released == b"repo_id,created_at,stars\n1,x,12\n2,y,13\n1,x,12\n"
    assert collect.release_table(released) == released


@pytest.mark.parametrize("table", [b"id,stars\n1,2\n", b"repo_id,stars\nabc,2\n", b"repo_id\n7\n"])
def test_release_refuses_an_unexpected_table(table):
    with pytest.raises(ValueError, match=r"repo_id|repository ID"):
        collect.release_table(table)


def test_run_writes_a_raw_table_and_metadata_that_agree(tmp_path, items):
    paths = RunPaths(tmp_path)
    client = FakeClient(
        {
            TimeSlice(DAY_1).query: items(900_001, 3) + items(900_004, 2, stars=100),
            TimeSlice(DAY_2).query: items(900_004, 1) + items(900_006, 2, stars=1000),
        }
    )

    assert run(client, (DAY_1, DAY_2), paths) == 0

    with paths.raw_table.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    metadata = json.loads(paths.metadata.read_text(encoding="utf-8"))
    digest = hashlib.sha256(paths.raw_table.read_bytes()).hexdigest()
    assert tuple(rows[0]) == FIELD_NAMES
    # Local keys instead of the GitHub IDs, also for a repository that is returned twice
    assert [int(row["repo_id"]) for row in rows] == [1, 2, 3, 4, 5, 4, 6, 7]
    assert all(b"90000" not in path.read_bytes() for path in (paths.raw_table, paths.metadata))
    assert b"\r" not in paths.raw_table.read_bytes()
    assert metadata["raw_table"] == {
        "file": "repositories_raw.csv",
        "rows": 8,
        "sha256": digest,
        "repo_id": collect.LOCAL_KEY,
    }
    assert metadata["sample"] == {
        "distinct_repositories": 7,
        "bands": {"low": 3, "medium": 2, "high": 2},
        "below_star_floor": [],
        "days_collected": 2,
    }
    assert [day["rows"] for day in metadata["days"]] == [5, 3]
    assert [day["missing"] for day in metadata["days"]] == [0, 0]


def test_no_written_file_contains_names_or_descriptions(tmp_path, items):
    paths = RunPaths(tmp_path)
    run(FakeClient({TimeSlice(DAY_1).query: items(1, 9, stars=5000)}), (DAY_1,), paths)
    written = [path for path in tmp_path.rglob("*") if path.is_file()]

    assert len(written) == 3
    assert all("SECRET" not in path.read_text(encoding="utf-8") for path in written)


def test_raw_table_is_never_overwritten(tmp_path):
    paths = RunPaths(tmp_path)
    paths.raw_table.write_text("original", encoding="utf-8")

    with pytest.raises(FileExistsError):
        collect.write_raw_table(paths.raw_table, b"new")
    assert paths.raw_table.read_text(encoding="utf-8") == "original"


def test_a_failure_while_finishing_does_not_block_the_next_run(tmp_path, items, monkeypatch):
    paths = RunPaths(tmp_path)
    pages = {TimeSlice(DAY_1).query: items(1, 5)}
    with monkeypatch.context() as broken:
        broken.setattr(collect, "build_metadata", lambda *args: 1 / 0)
        with pytest.raises(ZeroDivisionError):
            run(FakeClient(pages), (DAY_1,), paths)
    offline = FakeClient({})

    assert not paths.raw_table.exists()
    assert run(offline, (DAY_1,), paths) == 0
    assert offline.calls == []
    assert paths.raw_table.exists() and paths.metadata.exists()


def test_a_block_saves_progress_and_the_resume_time(tmp_path, items):
    paths = RunPaths(tmp_path)
    resume_after = START + timedelta(minutes=9)
    pages = {TimeSlice(DAY_1).query: items(1, 5), TimeSlice(DAY_2).query: items(6, 5)}
    client = FakeClient(pages, 2, AccessBlocked(429, resume_after))

    assert run(client, (DAY_1, DAY_2), paths) == collect.EXIT_BLOCKED
    assert collect.read_cooldown(paths.cooldown) == resume_after
    assert (paths.cache / f"{TimeSlice(DAY_1).label}.json").exists()
    assert not paths.raw_table.exists()


@pytest.fixture
def main_without_network(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "RAW_DIR", tmp_path)
    monkeypatch.setattr(collect, "read_token", lambda: pytest.fail("GitHub would be contacted"))
    return RunPaths(tmp_path)


def test_main_refuses_to_start_during_a_cooldown(main_without_network):
    paths = main_without_network
    collect.write_cooldown(paths.cooldown, datetime.now(UTC) + timedelta(hours=1))

    assert collect.main() == collect.EXIT_BLOCKED


def test_main_refuses_to_replace_existing_raw_data(main_without_network):
    main_without_network.raw_table.write_text("original", encoding="utf-8")

    assert collect.main() == collect.EXIT_ERROR


def test_main_runs_the_drawn_days_once_the_cooldown_is_over(tmp_path, monkeypatch, items):
    paths = RunPaths(tmp_path)
    monkeypatch.setattr(config, "RAW_DIR", tmp_path)
    monkeypatch.setattr(collect, "read_token", lambda: "token")
    monkeypatch.setattr(collect, "draw_days", lambda n_days, seed: (DAY_1,))
    client = FakeClient({TimeSlice(DAY_1).query: items(1, 4)})
    monkeypatch.setattr(collect, "GitHubSearchClient", lambda token, log_request: client)
    collect.write_cooldown(paths.cooldown, datetime.now(UTC) - timedelta(seconds=1))

    assert collect.main() == 0
    assert paths.raw_table.exists()
    assert not paths.cooldown.exists()


def test_request_log_gets_one_header_and_one_row_per_attempt(tmp_path):
    path = tmp_path / "nested" / "log.csv"
    collect.append_request(path, RequestLogEntry("t1", "q", 1, 1, "Timeout"))
    collect.append_request(path, RequestLogEntry("t2", "q", 1, 2, "ok", 200, 5, False, 5, 28))

    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 3
    assert lines[0].startswith("sent_at,query,page,attempt,outcome,http_status")
    assert lines[2] == "t2,q,1,2,ok,200,5,False,5,28"


def test_slice_result_is_immutable(tmp_path, items):
    (result,) = collect_slice(
        FakeClient({TimeSlice(DAY_1).query: items(1, 1)}), TimeSlice(DAY_1), tmp_path
    )

    assert isinstance(result, SliceResult)
    with pytest.raises(AttributeError):
        result.total_count = 5
