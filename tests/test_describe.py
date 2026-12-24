"""Checks on descriptive statistics, normality test and outlier counts."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.describe import band_shares, describe, level_shares, normality, outlier_counts

pytestmark = pytest.mark.unit


def test_statistics_use_sample_formulas():
    row = describe(pd.DataFrame({"x": [1, 2, 2, 3, 12]})).loc["x"]

    assert row["mean"] == 4
    assert row["median"] == row["mode"] == 2
    assert row["variance"] == pytest.approx(20.5)
    assert row["sd"] == pytest.approx(20.5**0.5)
    assert (row["q1"], row["q3"], row["iqr"]) == (2, 3, 1)
    assert row["cv_percent"] == pytest.approx(20.5**0.5 / 4 * 100)


def test_kurtosis_is_excess_and_a_normal_sample_has_values_near_zero():
    sample = np.random.default_rng(0).normal(size=50_000)

    row = describe(pd.DataFrame({"x": sample})).loc["x"]

    assert abs(row["skewness"]) < 0.05
    assert abs(row["excess_kurtosis"]) < 0.1


def test_number_of_modes_shows_ties():
    row = describe(pd.DataFrame({"x": [5, 5, 1, 1, 9]})).loc["x"]

    assert (row["mode"], row["n_modes"]) == (1, 2)


def test_outliers_are_counted_beyond_the_fences_on_both_sides():
    values = pd.DataFrame({"x": [-100, *range(1, 10), 100]})

    row = outlier_counts(values).loc["x"]

    assert (row["n_low"], row["n_high"]) == (1, 1)
    assert row["share"] == pytest.approx(2 / 11)


def test_value_on_the_fence_is_not_an_outlier():
    # Quartiles 1 and 3, so the upper fence is exactly 6
    values = pd.DataFrame({"x": [0, 1, 2, 3, 6]})

    assert outlier_counts(values).loc["x", "n_high"] == 0


def test_normality_test_separates_a_normal_from_a_skewed_sample():
    rng = np.random.default_rng(0)
    values = pd.DataFrame({"normal": rng.normal(size=500), "skewed": rng.exponential(size=500)})

    p_values = normality(values)["p_value"]

    assert p_values["normal"] > 0.05 > p_values["skewed"]


def test_level_shares_merge_rare_levels_and_sum_to_the_whole():
    levels = pd.Series(["a"] * 60 + ["b"] * 39 + ["c"])

    shares = level_shares(levels, min_share=0.02)

    assert shares["count"].to_dict() == {"a": 60, "b": 39, "Other (1 levels)": 1}
    assert shares["percent"].sum() == pytest.approx(100)


def test_band_shares_are_sorted_and_labelled_with_their_number_of_rows():
    levels = pd.Series(["a"] * 4 + ["b"] * 4 + ["c", "d"])
    bands = pd.Series(["low"] * 4 + ["low", "low", "medium", "high"] + ["low", "medium"])

    shares = band_shares(levels, bands, min_share=0.2)

    assert set(shares.index) == {"a (4)", "b (4)", "Other (2)"}
    assert shares.index[-1] == "a (4)"
    assert shares.loc["b (4)"].tolist() == [50, 25, 25]
