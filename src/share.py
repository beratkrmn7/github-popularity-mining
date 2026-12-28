"""Write a copy of the raw table for sharing, without IDs and without exact times.

A repository can be found on GitHub by its ID, but also by the second of its creation. The copy
therefore holds dates only. It still gives exactly the same analysis table, so every result can be
reproduced from it. **It is not anonymous**: ``shared_metadata.json`` shows how many rows are still
unique (docs/ETHICS.md, section 8). Run from the project root:

    python -m src.share              # write the copy
    python -m src.share --rebuild    # write data/processed from the copy
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from src import config
from src.clean import DATE_COLUMNS, clean, read_raw
from src.prepare import RAW_TABLE, write_tables

SHARED_DIR = config.PROJECT_ROOT / "data" / "shared"
SHARED_TABLE = SHARED_DIR / "repositories_shared.csv"
SHARED_METADATA = SHARED_DIR / "shared_metadata.json"

DAY_COLUMNS = {"created_at": "created_day", "pushed_at": "pushed_day", "collected_at": "collected_day"}  # fmt: skip  # noqa: E501
LEFT_OUT = {
    "repo_id": "points to one repository",
    "created_at, pushed_at, collected_at": "replaced by dates, because exact times can be searched",
    "query": "repeats the creation day",
}
UNCHANGED = (
    "size_kb",
    "language",
    "license_spdx",
    "owner_type",
    "n_topics",
    "description_length",
    "has_homepage",
    "has_wiki",
    "archived",
    "stars",
    "forks",
    "open_issues",
)
# Combinations that somebody could compare with GitHub
COMBINATIONS = (
    ("created_day", "stars"),
    ("created_day", "stars", "forks"),
    ("created_day", "size_kb", "language", "description_length"),
)


def shared_table(raw: pd.DataFrame) -> pd.DataFrame:
    """Return one row per repository, in the order of the raw table."""
    rows = raw.drop_duplicates("repo_id").reset_index(drop=True)
    days = {day: rows[time].dt.strftime("%Y-%m-%d") for time, day in DAY_COLUMNS.items()}
    # This mark needs the exact times, so it is computed before they are dropped
    mark = rows["pushed_at"] < rows["created_at"]
    return pd.DataFrame({**days, "pushed_before_created": mark}).join(rows[list(UNCHANGED)])


def analysis_table(shared: pd.DataFrame) -> pd.DataFrame:
    """Apply the cleaning rules to the shared copy."""
    times = {time: pd.to_datetime(shared[day], utc=True) for time, day in DAY_COLUMNS.items()}
    in_population = shared["stars"] >= config.MIN_STARS
    mark = shared.loc[in_population, "pushed_before_created"].reset_index(drop=True)
    cleaned = clean(shared.assign(repo_id=shared.index, **times))
    return cleaned.assign(pushed_before_created=mark)


def unique_percent(table: pd.DataFrame, columns: tuple[str, ...]) -> float:
    """Share of rows whose combination of values belongs to no other row."""
    return float((~table.duplicated(list(columns), keep=False)).mean() * 100)


def describe(raw: pd.DataFrame, shared: pd.DataFrame, content: bytes) -> dict:
    return {
        "file": SHARED_TABLE.name,
        "rows": len(shared),
        "sha256": hashlib.sha256(content).hexdigest(),
        "made_from": {
            "file": RAW_TABLE.name,
            "sha256": hashlib.sha256(RAW_TABLE.read_bytes()).hexdigest(),
        },
        "left_out": LEFT_OUT,
        "anonymous": False,
        "unique_rows_percent": {
            "raw table: created_at": unique_percent(raw, DATE_COLUMNS[:1]),
            **{", ".join(names): unique_percent(shared, names) for names in COMBINATIONS},
        },
    }


def rebuild(folder: Path) -> None:
    """Write the analysis table and the list of days without the raw table."""
    write_tables(analysis_table(pd.read_csv(SHARED_TABLE, keep_default_na=False)), folder)


def main() -> None:
    parser = argparse.ArgumentParser(description="Write or use the copy for sharing.")
    parser.add_argument("--rebuild", action="store_true", help="write data/processed from the copy")
    if parser.parse_args().rebuild:
        rebuild(config.PROCESSED_DIR)
    else:
        write_copy()


def write_copy() -> None:
    raw = read_raw(RAW_TABLE)
    shared = shared_table(raw)
    content = shared.to_csv(index=False, lineterminator="\n").encode("utf-8")
    metadata = describe(raw, shared, content)
    SHARED_DIR.mkdir(parents=True, exist_ok=True)
    SHARED_TABLE.write_bytes(content)
    SHARED_METADATA.write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    print(json.dumps(metadata["unique_rows_percent"], indent=2))


if __name__ == "__main__":
    main()
