"""Checks on the effect sizes and the cluster bootstrap."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from src.inference import cluster_bootstrap, compare_owner_types, count_stars, effects

pytestmark = pytest.mark.unit


@pytest.fixture
def table() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    n_rows = 2_000
    owners = rng.choice(["User", "Organization"], n_rows, p=[0.7, 0.3])
    stars = np.floor(10 * rng.pareto(1.0, n_rows) + 10 + 5 * (owners == "Organization"))
    days = rng.choice([f"2020-01-{day:02d}" for day in range(1, 11)], n_rows)
    return pd.DataFrame({"created_day": days, "owner_type": owners, "stars": stars.astype(int)})


def _by_owner(table: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    is_organization = table["owner_type"] == "Organization"
    return table.loc[is_organization, "stars"], table.loc[~is_organization, "stars"]


def test_rank_biserial_matches_the_u_statistic_of_scipy(table):
    organization, user = _by_owner(table)
    u = stats.mannwhitneyu(organization, user).statistic

    counts = count_stars(table)
    rank_biserial, _ = effects(counts.by_day.sum(axis=0), counts.stars)

    assert rank_biserial == pytest.approx(2 * u / (len(organization) * len(user)) - 1)


def test_difference_in_high_shares_is_organization_minus_user(table):
    organization, user = _by_owner(table)

    counts = count_stars(table)
    _, difference = effects(counts.by_day.sum(axis=0), counts.stars)

    expected = (organization >= 1_000).mean() - (user >= 1_000).mean()
    assert difference == pytest.approx(expected)


@pytest.mark.parametrize(
    ("organization", "user", "expected"), [([50], [20], 1), ([20], [50], -1), ([20], [20], 0)]
)
def test_rank_biserial_has_the_right_sign(organization, user, expected):
    table = pd.DataFrame(
        {
            "created_day": "2020-01-01",
            "owner_type": ["Organization"] * len(organization) + ["User"] * len(user),
            "stars": [*organization, *user],
        }
    )
    counts = count_stars(table)

    assert effects(counts.by_day.sum(axis=0), counts.stars)[0] == expected


def test_bootstrap_resamples_days_and_not_rows():
    # Rows vary strongly inside a day, but all days are identical, so nothing may vary
    day = pd.DataFrame({"owner_type": ["Organization", "User"] * 2, "stars": [5_000, 10, 20, 90]})
    table = pd.concat([day.assign(created_day=f"2020-01-{n:02d}") for n in range(1, 11)])

    resamples = cluster_bootstrap(count_stars(table), n_resamples=50, seed=1)

    assert np.ptp(resamples, axis=0) == pytest.approx([0, 0])


def test_bootstrap_is_reproducible(table):
    counts = count_stars(table)

    first, second = (cluster_bootstrap(counts, n_resamples=20, seed=42) for _ in range(2))

    np.testing.assert_array_equal(first, second)


def test_result_holds_group_sizes_test_and_intervals(table):
    result = compare_owner_types(table, n_resamples=200)

    assert result["n_organization"] + result["n_user"] == len(table)
    assert result["rank_biserial_low"] < result["rank_biserial"] < result["rank_biserial_high"]
    assert 0 <= result["p_value"] <= 1


def test_missing_owner_type_stops_the_comparison(table):
    counts = count_stars(table[table["owner_type"] == "User"])

    with pytest.raises(ValueError, match="Both owner types"):
        effects(counts.by_day.sum(axis=0), counts.stars)
