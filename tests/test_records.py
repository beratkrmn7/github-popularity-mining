"""Only the agreed fields may survive, and the bands must follow the proposal."""

from __future__ import annotations

from dataclasses import asdict

import pytest

from src.records import FIELD_NAMES, UnexpectedItemError, popularity_band, to_record

pytestmark = pytest.mark.unit

COLLECTED_AT = "2026-12-24T12:00:00+00:00"


def test_record_keeps_exactly_the_agreed_fields(make_item):
    record = to_record(make_item(), COLLECTED_AT, "some query")

    assert asdict(record) == {
        "repo_id": 1,
        "created_at": "2020-10-06T08:30:00Z",
        "pushed_at": "2021-01-01T00:00:00Z",
        "size_kb": 120,
        "language": "Python",
        "license_spdx": "MIT",
        "owner_type": "User",
        "n_topics": 2,
        "description_length": len("SECRET description"),
        "has_homepage": True,
        "has_wiki": True,
        "archived": False,
        "stars": 25,
        "forks": 3,
        "open_issues": 2,
        "collected_at": COLLECTED_AT,
        "query": "some query",
    }
    assert tuple(asdict(record)) == FIELD_NAMES


def test_record_contains_no_personal_or_descriptive_text(make_item):
    record = to_record(make_item(), COLLECTED_AT, "some query")

    assert "SECRET" not in repr(record)
    assert "987654" not in repr(record)


def test_missing_topics_field_stops_the_run(make_item):
    item = {key: value for key, value in make_item().items() if key != "topics"}

    with pytest.raises(UnexpectedItemError, match="topics"):
        to_record(item, COLLECTED_AT, "q")


@pytest.mark.parametrize("flag", ["private", "fork"])
def test_private_repositories_and_forks_stop_the_run_without_leaking_names(make_item, flag):
    with pytest.raises(UnexpectedItemError) as caught:
        to_record(make_item(**{flag: True}), COLLECTED_AT, "q")

    assert "SECRET" not in str(caught.value)


@pytest.mark.parametrize(
    ("license_info", "expected"),
    [
        (None, None),
        ({"key": "other", "spdx_id": "NOASSERTION"}, "NOASSERTION"),
        ({"key": "other", "spdx_id": None}, "NOASSERTION"),
        ({"key": "gpl-3.0", "spdx_id": "GPL-3.0"}, "GPL-3.0"),
    ],
)
def test_no_license_stays_distinct_from_an_unrecognised_license(make_item, license_info, expected):
    assert to_record(make_item(license=license_info), COLLECTED_AT, "q").license_spdx == expected


@pytest.mark.parametrize(
    ("homepage", "expected"), [(None, False), ("", False), ("  ", False), ("https://a.b", True)]
)
def test_blank_homepage_counts_as_no_homepage(make_item, homepage, expected):
    assert to_record(make_item(homepage=homepage), COLLECTED_AT, "q").has_homepage is expected


def test_null_fields_are_kept_as_null_or_zero(make_item):
    item = make_item(description=None, language=None, owner=None, pushed_at=None, topics=[])
    record = to_record(item, COLLECTED_AT, "q")

    assert (record.description_length, record.n_topics) == (0, 0)
    assert (record.language, record.owner_type, record.pushed_at) == (None, None, None)


@pytest.mark.parametrize(
    ("stars", "band"),
    [(10, "low"), (99, "low"), (100, "medium"), (999, "medium"), (1000, "high"), (50_000, "high")],
)
def test_band_boundaries_match_the_proposal(stars, band):
    assert popularity_band(stars) == band


def test_band_is_undefined_below_the_population_floor():
    with pytest.raises(ValueError, match="10"):
        popularity_band(9)
