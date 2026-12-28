"""Checks on the effect sizes and the cluster bootstrap."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from src.inference import (
    cluster_bootstrap,
    compare_owner_types,
    count_stars,
    daily_effects,
    daily_sign_test,
    effects,
    sign_test,
)

pytestmark = pytest.mark.unit


def few_days() -> pd.DataFrame:
    """Day 1 and 2: organizations ahead. Day 3: a tie. Day 4: no organization."""
    return pd.DataFrame(
        {
            "created_day": [1, 1, 1, 2, 2, 3, 3, 4],
            "owner_type": ["User", "Organization", "Organization", "User", "Organization",
                           "User", "Organization", "User"],
            "stars": [10, 1000, 20, 10, 1001, 10, 10, 1000],
        }
    )  # fmt: skip


def test_daily_sign_test_counts_each_day_once_and_leaves_out_ties_and_missing_groups():
    result = daily_sign_test(few_days())

    assert result["days_organization_higher"] == 2
    assert result["days_user_higher"] == 0
    assert result["days_tied"] == result["days_unpaired"] == 1
    assert result["sign_test_p"] == pytest.approx(0.5)  # 2 of 2 days: 2 * 0.5 ** 2
    assert result["rank_days_tied"] == 1


def test_daily_sign_test_without_any_difference_has_no_p_value():
    result = daily_sign_test(few_days().assign(stars=10))

    assert (result["days_organization_higher"], result["days_user_higher"]) == (0, 0)
    assert np.isnan(result["sign_test_p"]) and np.isnan(result["rank_sign_test_p"])


def test_sign_test_matches_the_binomial_formula_and_ignores_the_sign():
    differences = pd.Series([0.1] * 9 + [-0.2] * 2 + [0.0] * 3 + [np.nan])
    tail = sum(math.comb(11, k) for k in range(3)) / 2**11

    result = sign_test(differences)

    assert result[:4] == (9, 2, 3, 1)
    assert result.p_value == pytest.approx(2 * tail)
    assert sign_test(-differences).p_value == pytest.approx(result.p_value)


def test_equal_shares_from_groups_of_different_size_are_a_tie():
    # 1 of 3 and 2 of 6 repositories are high
    table = pd.DataFrame(
        {
            "created_day": "2020-01-01",
            "owner_type": ["Organization"] * 3 + ["User"] * 6,
            "stars": [5000, 10, 10, 5000, 5000, 10, 10, 10, 10],
        }
    )

    daily = daily_effects(table)

    assert daily["difference"].item() == 0
    assert daily["rank_biserial"].item() == 0


def test_daily_effects_match_pandas_and_scipy(table):
    daily = daily_effects(table)

    for day, rows in table.groupby("created_day"):
        organization, user = _by_owner(rows)
        u = stats.mannwhitneyu(organization, user).statistic
        expected = (organization >= 1_000).mean() - (user >= 1_000).mean()
        assert daily.loc[day, "difference"] == pytest.approx(expected)
        assert daily.loc[day, "rank_biserial"] == pytest.approx(
            2 * u / (len(organization) * len(user)) - 1
        )
        assert daily.loc[day, ["n_organization", "n_user"]].tolist() == [
            len(organization),
            len(user),
        ]


def test_sign_test_over_days_keeps_its_level_where_the_row_test_does_not():
    """Owner types differ on every single day, but in a random direction, so H0 of the days holds.

    The Mann-Whitney test treats all rows as independent and rejects far too often. The sign test
    over days stays near the level of 5%, which is why it was added.
    """
    rng = np.random.default_rng(7)
    n_runs, n_days, n_rows = 200, 20, 60
    owners = np.tile(["Organization", "User"], n_rows // 2)
    rejected = {"rows": 0, "days": 0}
    for _ in range(n_runs):
        shift = rng.normal(0, 1, n_days).repeat(n_rows) * np.tile(owners == "User", n_days)
        table = pd.DataFrame(
            {
                "created_day": np.arange(n_days).repeat(n_rows),
                "owner_type": np.tile(owners, n_days),
                "stars": np.floor(np.exp(4 + rng.normal(0, 1, n_days * n_rows) + shift)),
            }
        )
        organization, user = _by_owner(table)
        rejected["rows"] += stats.mannwhitneyu(organization, user).pvalue < 0.05
        rejected["days"] += daily_sign_test(table)["rank_sign_test_p"] < 0.05

    assert rejected["days"] / n_runs < 0.08
    assert rejected["rows"] / n_runs > 0.3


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
