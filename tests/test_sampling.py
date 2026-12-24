"""The sampling code must reproduce the design published in docs/PROPOSAL.md."""

from __future__ import annotations

import re
from collections import Counter
from datetime import date

import pytest

from src import config
from src.sampling import TimeSlice, draw_days, is_quota_met

pytestmark = pytest.mark.unit


def test_draw_matches_the_list_published_before_collection():
    proposal = (config.PROJECT_ROOT / "docs" / "PROPOSAL.md").read_text(encoding="utf-8")
    appendix = proposal.split("## Appendix A")[1].split("```")[1]
    published = tuple(
        date.fromisoformat(text) for text in re.findall(r"\d{4}-\d{2}-\d{2}", appendix)
    )

    assert len(published) == config.MAX_SAMPLED_DAYS
    assert draw_days(config.MAX_SAMPLED_DAYS, config.RANDOM_STATE) == published


def test_drawn_days_are_distinct_and_inside_the_population_window():
    days = draw_days(60, seed=7)

    assert len(set(days)) == 60
    assert all(config.POPULATION_START <= day <= config.POPULATION_END for day in days)


def test_every_block_of_seven_days_covers_every_year():
    days = draw_days(60, config.RANDOM_STATE)

    for start in range(0, 56, 7):
        assert Counter(day.year for day in days[start : start + 7]) == Counter(range(2019, 2026))


def test_a_shorter_draw_uses_the_same_block_order():
    assert draw_days(7, seed=3) == draw_days(7, seed=3)
    assert draw_days(7, seed=3) != draw_days(7, seed=4)


def test_query_covers_one_full_utc_day():
    assert TimeSlice(date(2020, 10, 6)).query == (
        "is:public stars:>=10 created:2020-10-06T00:00:00Z..2020-10-06T23:59:59Z"
    )


def test_halves_are_adjacent_and_cover_the_parent():
    first, second = TimeSlice(date(2020, 10, 6), 3, 6).halves()

    assert (first.start_hour, first.end_hour) == (3, 4)
    assert (second.start_hour, second.end_hour) == (4, 6)
    assert first.query.endswith("created:2020-10-06T03:00:00Z..2020-10-06T03:59:59Z")
    assert second.query.endswith("created:2020-10-06T04:00:00Z..2020-10-06T05:59:59Z")


def test_a_single_hour_cannot_be_split():
    with pytest.raises(ValueError, match="cannot be split"):
        TimeSlice(date(2020, 10, 6), 5, 6).halves()


@pytest.mark.parametrize(
    ("n_records", "n_high", "expected"),
    [(5000, 150, True), (4999, 400, False), (9000, 149, False), (0, 0, False)],
)
def test_both_minimums_are_needed_to_stop(n_records, n_high, expected):
    assert is_quota_met(n_records, n_high) is expected
