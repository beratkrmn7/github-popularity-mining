"""Checks on the cleaning rules of docs/PROPOSAL.md, Amendment 2."""

from __future__ import annotations

import pandas as pd
import pytest

from src.clean import COLUMNS, clean, is_empty_like, read_raw

pytestmark = pytest.mark.unit


def test_ages_are_differences_between_utc_calendar_dates(make_raw):
    raw = make_raw(
        created_at="2026-12-20T23:59:59Z",
        pushed_at="2026-12-23T23:59:59Z",
        collected_at="2026-12-24T00:00:01+00:00",
    )

    row = clean(raw).iloc[0]

    assert (row["age_days"], row["days_since_push"]) == (4, 1)
    assert row["created_day"] == "2026-12-20"


def test_empty_license_and_language_become_their_own_categories(make_raw):
    row = clean(make_raw(license_spdx="", language="")).iloc[0]

    assert (row["license"], row["language"]) == ("No license", "None detected")


def test_unrecognised_license_stays_separate(make_raw):
    assert clean(make_raw(license_spdx="NOASSERTION")).iloc[0]["license"] == "NOASSERTION"


@pytest.mark.parametrize("name", ["Vim script", "Vim Script"])
def test_old_and_new_language_name_are_unified(make_raw, name):
    assert clean(make_raw(language=name)).iloc[0]["language"] == "Vim Script"


@pytest.mark.parametrize(("stars", "band"), [(10, "low"), (100, "medium"), (1_000, "high")])
def test_band_follows_the_fixed_thresholds(make_raw, stars, band):
    assert clean(make_raw(stars=stars)).iloc[0]["popularity_band"] == band


def test_rows_outside_the_population_and_repeated_rows_are_removed(make_raw):
    raw = pd.concat([make_raw(repo_id=1), make_raw(repo_id=1), make_raw(repo_id=2, stars=9)])

    assert len(clean(raw)) == 1


@pytest.mark.parametrize(
    ("pushed_at", "expected"),
    [("2020-10-06T08:29:59Z", True), ("2020-10-06T08:30:00Z", False)],
)
def test_push_before_creation_is_marked_and_kept(make_raw, pushed_at, expected):
    cleaned = clean(make_raw(created_at="2020-10-06T08:30:00Z", pushed_at=pushed_at))

    assert cleaned["pushed_before_created"].tolist() == [expected]


EMPTY = {
    "size_kb": 1,
    "language": "",
    "license_spdx": "",
    "n_topics": 0,
    "description_length": 0,
    "owner_type": "User",
}


def test_repository_without_any_content_is_marked_as_empty_like(make_raw):
    assert is_empty_like(make_raw(**EMPTY)).tolist() == [True]


@pytest.mark.parametrize(
    "change",
    [
        {"size_kb": 2},
        {"language": "C"},
        {"license_spdx": "MIT"},
        {"n_topics": 1},
        {"description_length": 1},
        {"owner_type": "Organization"},
    ],
)
def test_one_sign_of_content_is_enough_to_not_be_empty_like(make_raw, change):
    assert is_empty_like(make_raw(**{**EMPTY, **change})).tolist() == [False]


def test_identifier_and_query_are_left_out(make_raw):
    cleaned = clean(make_raw())

    assert tuple(cleaned.columns) == COLUMNS
    assert not {"repo_id", "query", "created_at", "pushed_at", "collected_at"} & set(COLUMNS)


def test_cleaning_does_not_change_its_input(make_raw):
    raw = make_raw(language="Vim script")
    before = raw.copy(deep=True)

    clean(raw)

    pd.testing.assert_frame_equal(raw, before)


def test_missing_date_stops_the_cleaning(make_raw):
    with pytest.raises(ValueError, match="pushed_at"):
        clean(make_raw(pushed_at=None))


def test_reading_keeps_empty_cells_and_the_text_none_apart(make_raw, tmp_path):
    path = tmp_path / "raw.csv"
    make_raw(language="", license_spdx="NA").to_csv(path, index=False)

    row = read_raw(path).iloc[0]

    assert (row["language"], row["license_spdx"]) == ("", "NA")
