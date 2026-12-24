"""Descriptive statistics, normality test and outlier counts for numeric columns."""

from __future__ import annotations

import pandas as pd
from scipy import stats

from src.split import BANDS

IQR_FACTOR = 1.5


def describe(values: pd.DataFrame) -> pd.DataFrame:
    """Return one row of statistics per column.

    Variance and standard deviation use the sample formulas (n - 1). Skewness and kurtosis are the
    bias-corrected versions of pandas, and kurtosis is excess kurtosis (0 for a normal curve).
    """
    return pd.DataFrame({name: _describe_column(values[name]) for name in values}).T


def _describe_column(column: pd.Series) -> dict[str, float]:
    q1, median, q3 = column.quantile([0.25, 0.5, 0.75])
    modes = column.mode()
    return {
        "mean": column.mean(),
        "median": median,
        "mode": modes.iloc[0],
        "n_modes": len(modes),
        "variance": column.var(ddof=1),
        "sd": column.std(ddof=1),
        "min": column.min(),
        "q1": q1,
        "q3": q3,
        "iqr": q3 - q1,
        "max": column.max(),
        "skewness": column.skew(),
        "excess_kurtosis": column.kurt(),
        "cv_percent": column.std(ddof=1) / abs(column.mean()) * 100,
    }


def outlier_counts(values: pd.DataFrame) -> pd.DataFrame:
    """Count the values beyond the fences Q1 - 1.5 IQR and Q3 + 1.5 IQR of each column."""
    q1, q3 = values.quantile(0.25), values.quantile(0.75)
    low, high = q1 - IQR_FACTOR * (q3 - q1), q3 + IQR_FACTOR * (q3 - q1)
    n_low, n_high = (values < low).sum(), (values > high).sum()
    return pd.DataFrame(
        {
            "lower_fence": low,
            "upper_fence": high,
            "n_low": n_low,
            "n_high": n_high,
            "share": (n_low + n_high) / len(values),
        }
    )


def normality(values: pd.DataFrame) -> pd.DataFrame:
    """Run the D'Agostino-Pearson test, which combines skewness and kurtosis, on each column."""
    results = {name: stats.normaltest(values[name]) for name in values}
    return pd.DataFrame(
        {name: {"k2": test.statistic, "p_value": test.pvalue} for name, test in results.items()}
    ).T


def level_shares(levels: pd.Series, min_share: float = 0.0) -> pd.DataFrame:
    """Count the levels of a category. Levels below ``min_share`` are shown as one row."""
    counts = levels.value_counts()
    is_rare = counts < min_share * len(levels)
    shown = counts[~is_rare]
    if is_rare.any():
        shown = pd.concat(
            [shown, pd.Series({f"Other ({is_rare.sum()} levels)": counts[is_rare].sum()})]
        )
    return pd.DataFrame({"count": shown, "percent": shown / len(levels) * 100})


def band_shares(levels: pd.Series, bands: pd.Series, min_share: float = 0.0) -> pd.DataFrame:
    """Return the share of each popularity band in percent, for every level of a category.

    Levels below ``min_share`` are merged into "Other". The label of a level holds its number of
    rows, and the levels are sorted by their share of repositories above the low band.
    """
    shares = levels.map(levels.value_counts(normalize=True))
    merged = levels.astype(str).where(shares >= min_share, "Other")
    percent = pd.crosstab(merged, bands, normalize="index") * 100
    percent = percent.reindex(columns=list(BANDS), fill_value=0.0).sort_values("low")
    counts = merged.value_counts()
    return percent.rename(index={level: f"{level} ({counts[level]:,})" for level in percent.index})
