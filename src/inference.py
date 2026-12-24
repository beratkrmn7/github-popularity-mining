"""The planned comparison of organization-owned and user-owned repositories.

Repositories created on the same day are not independent, so uncertainty comes from a cluster
bootstrap that resamples whole days (docs/PROPOSAL.md, Amendments 1 and 2). Star counts are first
tabulated by day and owner type. A resample is then a weighted sum of tables, which gives the same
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


def compare_owner_types(table: pd.DataFrame, n_resamples: int = N_RESAMPLES) -> pd.Series:
    """Run the two-sided Mann-Whitney U test and add both effects with their intervals."""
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
        },
        dtype=object,
    )
