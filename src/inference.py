"""The planned comparison of organization-owned and user-owned repositories.

H0: the distributions of star counts are the same for both owner types. H1: they differ
(two-sided, 5% level). Equal distributions imply a rank-biserial correlation of 0.

Repositories created on the same day may depend on each other, so uncertainty comes from a cluster
bootstrap that resamples whole days (docs/PROPOSAL.md, Amendments 1 and 2). This preserves the
dependence within days. It treats the days as approximately independent and does not keep the number
of days per year, so the coverage of the intervals is approximate. Star counts are first tabulated
by day and owner type. A resample is then a weighted sum of tables, which gives the same
result as copying the rows and is much faster.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
import pandas as pd
from scipy import stats

from src import config

ORGANIZATION, USER = "Organization", "User"
OWNER_TYPES = (ORGANIZATION, USER)
N_RESAMPLES = 10_000
CONFIDENCE = 0.95


class StarCounts(NamedTuple):
    """Number of repositories by day, owner type and star count."""

    by_day: np.ndarray  # shape: days x owner types x distinct star counts
    stars: np.ndarray  # the distinct star counts in ascending order


class SignTest(NamedTuple):
    """Days with a positive, negative, zero or missing difference, and the exact p-value."""

    positive: int
    negative: int
    tied: int
    missing: int
    p_value: float


def count_stars(table: pd.DataFrame) -> StarCounts:
    """Tabulate the star counts of each day and owner type."""
    days, day_index = np.unique(table["created_day"].astype(str), return_inverse=True)
    stars, star_index = np.unique(table["stars"], return_inverse=True)
    owner_index = table["owner_type"].map(OWNER_TYPES.index).to_numpy()
    by_day = np.zeros((len(days), len(OWNER_TYPES), len(stars)))
    np.add.at(by_day, (day_index, owner_index, star_index), 1)
    return StarCounts(by_day, stars)


def effects(counts: np.ndarray, stars: np.ndarray) -> tuple[float, float]:
    """Return the rank-biserial correlation and the difference in high shares.

    ``counts`` has one row per owner type. Both effects are positive when organizations have more.
    """
    group_sizes = counts.sum(axis=1, keepdims=True)
    if not group_sizes.all():
        raise ValueError("Both owner types are needed to compare them.")
    organization, user = counts / group_sizes
    user_below = np.cumsum(user) - user
    user_above = 1 - np.cumsum(user)
    rank_biserial = organization @ (user_below - user_above)
    is_high = stars >= config.HIGH_MIN_STARS
    return float(rank_biserial), float(organization[is_high].sum() - user[is_high].sum())


def cluster_bootstrap(counts: StarCounts, n_resamples: int, seed: int) -> np.ndarray:
    """Draw days with replacement and return both effects for every resample."""
    rng = np.random.default_rng(seed)
    n_days = len(counts.by_day)
    draws = (rng.integers(0, n_days, n_days) for _ in range(n_resamples))
    times_drawn = (np.bincount(days, minlength=n_days).astype(float) for days in draws)
    resampled = (np.tensordot(times, counts.by_day, axes=1) for times in times_drawn)
    return np.array([effects(resample, counts.stars) for resample in resampled])


def daily_effects(table: pd.DataFrame) -> pd.DataFrame:
    """Compare the two owner types inside every day, one row per day.

    A day without one of the owner types has no comparison and gets NaN. The differences are built
    from whole numbers, so a tie is exactly zero.
    """
    counts = count_stars(table)
    organization, user = counts.by_day[:, 0], counts.by_day[:, 1]
    n_organization, n_user = organization.sum(axis=1), user.sum(axis=1)
    is_high = counts.stars >= config.HIGH_MIN_STARS
    up_to = np.cumsum(user, axis=1)
    wins_minus_losses = (organization * (up_to - user - (n_user[:, None] - up_to))).sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        share_organization = organization[:, is_high].sum(axis=1) / n_organization
        share_user = user[:, is_high].sum(axis=1) / n_user
        rank_biserial = wins_minus_losses / (n_organization * n_user)
    return pd.DataFrame(
        {
            "n_organization": n_organization.astype(int),
            "n_user": n_user.astype(int),
            "high_share_organization": share_organization,
            "high_share_user": share_user,
            "difference": share_organization - share_user,
            "rank_biserial": rank_biserial,
        },
        index=pd.Index(np.unique(table["created_day"].astype(str)), name="created_day"),
    )


def sign_test(differences: pd.Series) -> SignTest:
    """Two-sided exact sign test. Every day has one vote. Ties and missing days have none."""
    positive, negative = int((differences > 0).sum()), int((differences < 0).sum())
    n_votes = positive + negative
    p_value = stats.binomtest(positive, n_votes, 0.5).pvalue if n_votes else float("nan")
    missing = int(differences.isna().sum())
    return SignTest(positive, negative, len(differences) - n_votes - missing, missing, p_value)


def daily_sign_test(table: pd.DataFrame) -> dict[str, int | float]:
    """Post-hoc sensitivity analysis: in how many days are organizations ahead?

    It was added in the final review and is not part of the plan (docs/PROPOSAL.md, Amendment 6).
    The test is done for the daily difference in high shares and for the daily rank-biserial
    correlation, which is the effect of the planned test inside one day. H0: among the days without
    a tie, either owner type is equally likely to have the larger value. H1: the probabilities
    differ. This is no direct test of equal star distributions.
    """
    daily = daily_effects(table)
    shares, ranks = sign_test(daily["difference"]), sign_test(daily["rank_biserial"])
    return {
        "days_organization_higher": shares.positive,
        "days_user_higher": shares.negative,
        "days_tied": shares.tied,
        "days_unpaired": shares.missing,
        "sign_test_p": shares.p_value,
        "median_daily_difference": daily["difference"].median(),
        "rank_days_organization_higher": ranks.positive,
        "rank_days_user_higher": ranks.negative,
        "rank_days_tied": ranks.tied,
        "rank_sign_test_p": ranks.p_value,
        "median_daily_rank_biserial": daily["rank_biserial"].median(),
    }


def compare_owner_types(table: pd.DataFrame, n_resamples: int = N_RESAMPLES) -> pd.Series:
    """Run the planned two-sided Mann-Whitney U test and add what respects the days.

    ``p_value`` assumes independent rows, which cannot be assumed for repositories of one day. The
    intervals and the sign tests need independent days, but not independent rows.
    """
    organization, user = (table.loc[table["owner_type"] == name, "stars"] for name in OWNER_TYPES)
    test = stats.mannwhitneyu(organization, user, alternative="two-sided", method="asymptotic")
    counts = count_stars(table)
    rank_biserial, difference = effects(counts.by_day.sum(axis=0), counts.stars)
    resamples = cluster_bootstrap(counts, n_resamples, config.RANDOM_STATE)
    tail = (1 - CONFIDENCE) / 2
    (r_low, d_low), (r_high, d_high) = np.quantile(resamples, [tail, 1 - tail], axis=0)
    return pd.Series(
        {
            "n_organization": len(organization),
            "n_user": len(user),
            "median_organization": organization.median(),
            "median_user": user.median(),
            "u_statistic": test.statistic,
            "p_value": test.pvalue,
            "rank_biserial": rank_biserial,
            "rank_biserial_low": r_low,
            "rank_biserial_high": r_high,
            "high_share_organization": (organization >= config.HIGH_MIN_STARS).mean(),
            "high_share_user": (user >= config.HIGH_MIN_STARS).mean(),
            "difference": difference,
            "difference_low": d_low,
            "difference_high": d_high,
            **daily_sign_test(table),
        },
        dtype=object,
    )
