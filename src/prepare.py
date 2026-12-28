"""Clean the raw table and split it by day. This runs before any exploratory analysis.

Run from the project root:

    python -m src.prepare
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src import config
from src.clean import clean, read_raw
from src.split import add_split, days_by_split

RAW_TABLE = config.RAW_DIR / "repositories_raw.csv"
CLEAN_TABLE = config.PROCESSED_DIR / "repositories_clean.csv"
SPLIT_DAYS = config.PROCESSED_DIR / "split_days.csv"


def main() -> None:
    write_tables(clean(read_raw(RAW_TABLE)), config.PROCESSED_DIR)


def write_tables(cleaned: pd.DataFrame, folder: Path) -> None:
    """Add the split and write the analysis table and the list of days."""
    table = add_split(cleaned)
    folder.mkdir(parents=True, exist_ok=True)
    _write(table, folder / CLEAN_TABLE.name)
    _write(days_by_split(table), folder / SPLIT_DAYS.name)
    print(f"{len(table):,} repositories written to {CLEAN_TABLE.name}")


def _write(table: pd.DataFrame, path: Path) -> None:
    table.to_csv(path, index=False, lineterminator="\n")


if __name__ == "__main__":
    main()
