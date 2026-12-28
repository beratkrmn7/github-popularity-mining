"""Collect the raw repository table from the GitHub Search API.

Run from the project root:

    python -m src.collect

The run can be interrupted and started again. Completed time ranges are read from the cache.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import logging
import platform
import sys
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, fields
from datetime import UTC, date, datetime
from functools import partial
from pathlib import Path
from typing import Any, Protocol

import requests

from src import config
from src.github_client import (
    AccessBlocked,
    GitHubSearchClient,
    RequestLogEntry,
    SearchPage,
    read_token,
)
from src.records import FIELD_NAMES, RepoRecord, popularity_band, to_record
from src.sampling import TimeSlice, draw_days

EXIT_ERROR = 1
EXIT_BLOCKED = 2
LOCAL_KEY = "local key in first-appearance order"  # how the metadata describe repo_id
MAX_PAGES_PER_QUERY = config.MAX_RESULTS_PER_QUERY // config.RESULTS_PER_PAGE

logger = logging.getLogger(__name__)


class SearchClient(Protocol):
    def search(self, query: str, page: int) -> SearchPage: ...


@dataclass(frozen=True)
class RunPaths:
    """Every file that one collection run writes."""

    directory: Path

    @property
    def raw_table(self) -> Path:
        return self.directory / "repositories_raw.csv"

    @property
    def request_log(self) -> Path:
        return self.directory / "request_log.csv"

    @property
    def metadata(self) -> Path:
        return self.directory / "collection_metadata.json"

    @property
    def cache(self) -> Path:
        return self.directory / ".cache"

    @property
    def cooldown(self) -> Path:
        return self.cache / "cooldown.txt"


@dataclass(frozen=True)
class SliceResult:
    """All records of one time range, and what the API reported about that range."""

    day: str
    label: str
    query: str
    total_count: int
    n_pages: int
    records: tuple[RepoRecord, ...]


# --- Downloading -----------------------------------------------------------------------------


def fetch_slice(client: SearchClient, time_slice: TimeSlice) -> SliceResult | None:
    """Download every page of a time range. Return None if the range must be split.

    That is the case when it exceeds the result limit, or when GitHub still reports incomplete
    results after the client's last attempt.
    """
    pages: tuple[SearchPage, ...] = ()
    has_next = True
    while has_next and len(pages) < MAX_PAGES_PER_QUERY:
        page = client.search(time_slice.query, page=len(pages) + 1)
        if page.incomplete_results or page.total_count > config.MAX_RESULTS_PER_QUERY:
            return None
        pages = (*pages, page)
        has_next = page.has_next
    return SliceResult(
        day=time_slice.day.isoformat(),
        label=time_slice.label,
        query=time_slice.query,
        total_count=max(page.total_count for page in pages),
        n_pages=len(pages),
        records=tuple(
            to_record(item, page.received_at.isoformat(timespec="seconds"), time_slice.query)
            for page in pages
            for item in page.items
        ),
    )


def collect_slice(
    client: SearchClient, time_slice: TimeSlice, cache_dir: Path
) -> tuple[SliceResult, ...]:
    """Get a time range from the cache or the API, halving it while it cannot be complete."""
    cached = load_slice(cache_dir, time_slice)
    if cached is not None:
        return (cached,)
    result = fetch_slice(client, time_slice)
    if result is None:
        logger.info("%s is incomplete or above 1,000 results and is split", time_slice.label)
        halves = time_slice.halves()
        return tuple(part for half in halves for part in collect_slice(client, half, cache_dir))
    save_slice(cache_dir, result)
    return (result,)


def collect_days(
    client: SearchClient, days: Sequence[date], cache_dir: Path
) -> tuple[SliceResult, ...]:
    """Collect every given day completely. The counts have no influence on when to stop."""
    results: tuple[SliceResult, ...] = ()
    for position, day in enumerate(days, start=1):
        parts = collect_slice(client, TimeSlice(day), cache_dir)
        n_rows = sum(len(part.records) for part in parts)
        logger.info("Day %d of %d (%s): %d rows", position, len(days), day, n_rows)
        results = (*results, *parts)
    return results


# --- Counting --------------------------------------------------------------------------------


def distinct_records(results: Iterable[SliceResult]) -> tuple[RepoRecord, ...]:
    """Keep the first record of every repository."""
    by_id: dict[int, RepoRecord] = {}
    for result in results:
        for record in result.records:
            by_id.setdefault(record.repo_id, record)
    return tuple(by_id.values())


def eligible_records(results: Iterable[SliceResult]) -> tuple[RepoRecord, ...]:
    """Distinct repositories that still have enough stars. The search index can lag behind."""
    return tuple(r for r in distinct_records(results) if r.stars >= config.MIN_STARS)


def count_high(records: Iterable[RepoRecord]) -> int:
    return sum(record.stars >= config.HIGH_MIN_STARS for record in records)


# --- Files -----------------------------------------------------------------------------------


def load_slice(cache_dir: Path, time_slice: TimeSlice) -> SliceResult | None:
    path = cache_dir / f"{time_slice.label}.json"
    if not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    if data["query"] != time_slice.query:
        raise ValueError(f"{path.name} comes from a different query. Remove the cache first.")
    return SliceResult(
        day=data["day"],
        label=data["label"],
        query=data["query"],
        total_count=data["total_count"],
        n_pages=data["n_pages"],
        records=tuple(RepoRecord(**row) for row in data["records"]),
    )


def save_slice(cache_dir: Path, result: SliceResult) -> None:
    """Write the file in one step, so an interrupted run never leaves half a range behind."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"{result.label}.json"
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(asdict(result)), encoding="utf-8")
    temporary.replace(path)


def append_request(path: Path, entry: RequestLogEntry) -> None:
    """Add one HTTP attempt to the request log."""
    path.parent.mkdir(parents=True, exist_ok=True)
    is_new = not path.exists()
    with path.open("a", encoding="utf-8", newline="") as handle:
        names = [field.name for field in fields(entry)]
        writer = csv.DictWriter(handle, fieldnames=names, lineterminator="\n")
        if is_new:
            writer.writeheader()
        writer.writerow(asdict(entry))


def release_table(table: bytes) -> bytes:
    """Replace GitHub IDs with first-occurrence keys without changing any other field."""
    header, *rows = table.splitlines(keepends=True)
    if not header.startswith(b"repo_id,"):
        raise ValueError("Expected repo_id as the first field.")
    keys: dict[bytes, int] = {}
    output = bytearray(header)
    for row in rows:
        identifier, comma, fields_after_id = row.partition(b",")
        if not comma or not identifier.isdigit():
            raise ValueError("Invalid repository ID.")
        key = keys.setdefault(identifier, len(keys) + 1)
        output.extend(str(key).encode("ascii") + comma + fields_after_id)
    return bytes(output)


def to_csv(results: Iterable[SliceResult]) -> bytes:
    """Render every received row, repeats included."""
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=FIELD_NAMES, lineterminator="\n")
    writer.writeheader()
    writer.writerows(asdict(record) for result in results for record in result.records)
    return buffer.getvalue().encode("utf-8")


def write_raw_table(path: Path, table: bytes) -> None:
    """Create the raw table. An existing table is never replaced."""
    with path.open("xb") as handle:
        handle.write(table)


def read_cooldown(path: Path) -> datetime | None:
    if not path.exists():
        return None
    return datetime.fromisoformat(path.read_text(encoding="utf-8").strip())


def write_cooldown(path: Path, resume_after: datetime) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(resume_after.isoformat(), encoding="utf-8")


# --- Provenance ------------------------------------------------------------------------------


def describe_day(day: str, results: Iterable[SliceResult]) -> dict[str, Any]:
    """Summarise one sampled day. ``missing`` compares received records with the API total."""
    parts = [result for result in results if result.day == day]
    rows = sum(len(part.records) for part in parts)
    n_distinct = len(distinct_records(parts))
    eligible = eligible_records(parts)
    total_count = sum(part.total_count for part in parts)
    return {
        "day": day,
        "time_ranges": len(parts),
        "pages": sum(part.n_pages for part in parts),
        "total_count": total_count,
        "rows": rows,
        "repeated": rows - n_distinct,
        "missing": total_count - n_distinct,
        "repositories": len(eligible),
        "high": count_high(eligible),
    }


def build_metadata(
    results: Sequence[SliceResult], days: Sequence[date], file_name: str, table: bytes
) -> dict[str, Any]:
    """Describe the request settings, the sampling design and the outcome of a run."""
    sample = eligible_records(results)
    bands = Counter(popularity_band(record.stars) for record in sample)
    collected_days = tuple(dict.fromkeys(result.day for result in results))
    return {
        "endpoint": config.SEARCH_URL,
        "api_version": config.API_VERSION,
        "query_template": TimeSlice(days[0]).query.replace(str(days[0]), "<day>"),
        "results_per_page": config.RESULTS_PER_PAGE,
        "max_searches_per_minute": config.MAX_SEARCHES_PER_MINUTE,
        "seed": config.RANDOM_STATE,
        "drawn_days": [str(day) for day in days],
        "software": {
            "python": platform.python_version(),
            "requests": requests.__version__,
            "system": platform.system(),
        },
        "raw_table": {
            "file": file_name,
            "rows": sum(len(result.records) for result in results),
            "sha256": hashlib.sha256(table).hexdigest(),
            "repo_id": LOCAL_KEY,
        },
        "sample": {
            "distinct_repositories": len(sample),
            "bands": {band: bands[band] for band in ("low", "medium", "high")},
            "below_star_floor": [
                {"day": record.created_at[:10], "stars": record.stars}
                for record in distinct_records(results)
                if record.stars < config.MIN_STARS
            ],
            "days_collected": len(collected_days),
        },
        "days": [describe_day(day, results) for day in collected_days],
    }


# --- Entry point -----------------------------------------------------------------------------


def run(client: SearchClient, days: Sequence[date], paths: RunPaths) -> int:
    """Collect the days, then write the metadata and the raw table.

    The raw table comes last, because its presence marks a finished run.
    """
    try:
        results = collect_days(client, days, paths.cache)
    except AccessBlocked as blocked:
        write_cooldown(paths.cooldown, blocked.resume_after)
        logger.error("%s Progress is saved. Run the same command again after that.", blocked)
        return EXIT_BLOCKED

    table = release_table(to_csv(results))
    metadata = build_metadata(results, days, paths.raw_table.name, table)
    paths.metadata.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8", newline="\n")
    write_raw_table(paths.raw_table, table)
    paths.cooldown.unlink(missing_ok=True)
    logger.info("Finished: %s", metadata["sample"])
    return 0


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    paths = RunPaths(config.RAW_DIR)
    if paths.raw_table.exists():
        logger.error("%s already exists. Raw data are never replaced.", paths.raw_table.name)
        return EXIT_ERROR
    resume_after = read_cooldown(paths.cooldown)
    if resume_after is not None and datetime.now(UTC) < resume_after:
        logger.error("GitHub blocked the last run. Try again after %s.", resume_after.isoformat())
        return EXIT_BLOCKED

    client = GitHubSearchClient(read_token(), partial(append_request, paths.request_log))
    return run(client, draw_days(config.SAMPLED_DAYS, config.RANDOM_STATE), paths)


if __name__ == "__main__":
    sys.exit(main())
