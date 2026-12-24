"""Reduces one API item to the fields this project may keep (docs/ETHICS.md, section 5)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields
from typing import Any

from src import config

REQUIRED_KEYS = (
    "id",
    "created_at",
    "pushed_at",
    "size",
    "language",
    "license",
    "owner",
    "topics",
    "description",
    "homepage",
    "has_wiki",
    "archived",
    "stargazers_count",
    "forks_count",
    "open_issues_count",
    "private",
    "fork",
)
UNRECOGNISED_LICENSE = "NOASSERTION"


class UnexpectedItemError(RuntimeError):
    """An API item breaks an assumption of the study, so collection must stop."""


@dataclass(frozen=True)
class RepoRecord:
    """One repository as observed at collection time. See docs/DATA_DICTIONARY.md."""

    repo_id: int
    created_at: str
    pushed_at: str | None
    size_kb: int
    language: str | None
    license_spdx: str | None
    owner_type: str | None
    n_topics: int
    description_length: int
    has_homepage: bool
    has_wiki: bool
    archived: bool
    stars: int
    forks: int
    open_issues: int
    collected_at: str
    query: str


FIELD_NAMES = tuple(field.name for field in fields(RepoRecord))


def to_record(item: Mapping[str, Any], collected_at: str, query: str) -> RepoRecord:
    """Keep the agreed fields and drop everything that names a person or a repository."""
    missing = [key for key in REQUIRED_KEYS if key not in item]
    if missing:
        raise UnexpectedItemError(f"The API response lacks these fields: {', '.join(missing)}.")
    if item["private"] or item["fork"]:
        raise UnexpectedItemError("The API returned a private repository or a fork.")

    return RepoRecord(
        repo_id=item["id"],
        created_at=item["created_at"],
        pushed_at=item["pushed_at"],
        size_kb=item["size"],
        language=item["language"],
        license_spdx=_license_id(item["license"]),
        owner_type=(item["owner"] or {}).get("type"),
        n_topics=len(item["topics"]),
        description_length=len(item["description"] or ""),
        has_homepage=bool((item["homepage"] or "").strip()),
        has_wiki=item["has_wiki"],
        archived=item["archived"],
        stars=item["stargazers_count"],
        forks=item["forks_count"],
        open_issues=item["open_issues_count"],
        collected_at=collected_at,
        query=query,
    )


def popularity_band(stars: int) -> str:
    """Return the target band defined in docs/PROPOSAL.md, section 2."""
    if stars < config.MIN_STARS:
        raise ValueError(f"Bands start at {config.MIN_STARS} stars, got {stars}.")
    if stars < config.MEDIUM_MIN_STARS:
        return "low"
    if stars < config.HIGH_MIN_STARS:
        return "medium"
    return "high"


def _license_id(license_info: Mapping[str, Any] | None) -> str | None:
    """None means that GitHub found no license. A license it cannot name is NOASSERTION."""
    if license_info is None:
        return None
    return license_info.get("spdx_id") or UNRECOGNISED_LICENSE
