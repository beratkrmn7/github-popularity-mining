"""Cleaning rules of docs/PROPOSAL.md, Amendment 2. No rule here learns from the data."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src import config
from src.records import popularity_band

NO_LANGUAGE = "None detected"
NO_LICENSE = "No license"
RENAMED_LANGUAGES = {"Vim script": "Vim Script"}
EMPTY_LIKE_MAX_KB = 1
DATE_COLUMNS = ("created_at", "pushed_at", "collected_at")

COLUMNS = (
    "created_day",
    "popularity_band",
    "age_days",
    "size_kb",
    "days_since_push",
    "n_topics",
    "description_length",
    "language",
    "license",
    "owner_type",
    "has_homepage",
    "has_wiki",
    "archived",
    "stars",
    "forks",
    "open_issues",
    "pushed_before_created",
    "is_empty_like",
)


def read_raw(path: Path) -> pd.DataFrame:
    """Read the raw table. Empty cells stay empty text instead of becoming NaN."""
    raw = pd.read_csv(path, keep_default_na=False)
    return raw.assign(**{name: pd.to_datetime(raw[name], utc=True) for name in DATE_COLUMNS})


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    """Return the analysis table: one row per repository of the population, without its ID."""
    _require_dates(raw)
    rows = raw.drop_duplicates("repo_id")
    rows = rows[rows["stars"] >= config.MIN_STARS].reset_index(drop=True)
    created, pushed, collected = (rows[name].dt.normalize() for name in DATE_COLUMNS)
    return rows.assign(
        created_day=created.dt.strftime("%Y-%m-%d"),
        popularity_band=rows["stars"].map(popularity_band),
        age_days=(collected - created).dt.days,
        days_since_push=(collected - pushed).dt.days,
        language=rows["language"].replace({**RENAMED_LANGUAGES, "": NO_LANGUAGE}),
        license=rows["license_spdx"].replace({"": NO_LICENSE}),
        pushed_before_created=rows["pushed_at"] < rows["created_at"],
        is_empty_like=is_empty_like(rows),
    )[list(COLUMNS)]


def is_empty_like(raw: pd.DataFrame) -> pd.Series:
    """Mark user-owned repositories that show no content in any stored field."""
    return (
        (raw["size_kb"] <= EMPTY_LIKE_MAX_KB)
        & (raw["language"] == "")
        & (raw["license_spdx"] == "")
        & (raw["n_topics"] == 0)
        & (raw["description_length"] == 0)
        & (raw["owner_type"] == "User")
    )


def _require_dates(raw: pd.DataFrame) -> None:
    incomplete = [name for name in DATE_COLUMNS if raw[name].isna().any()]
    if incomplete:
        raise ValueError(f"Dates are missing in: {', '.join(incomplete)}.")
