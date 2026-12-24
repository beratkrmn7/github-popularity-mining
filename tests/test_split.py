"""Checks on the grouped train/test split."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import config
from src.split import TEST, TRAIN, add_split, days_by_split

pytestmark = pytest.mark.unit

N_DAYS = 20
ROWS_PER_DAY = 50


@pytest.fixture
def table() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    n_rows = N_DAYS * ROWS_PER_DAY
    return pd.DataFrame(
        {
            "created_day": np.repeat([f"2020-01-{d:02d}" for d in range(1, N_DAYS + 1)], 50),
            "popularity_band": rng.choice(["low", "medium", "high"], n_rows, p=[0.8, 0.15, 0.05]),
        }
    )


def test_every_day_is_on_one_side_only(table):
    sides = add_split(table).groupby("created_day")["split"].nunique()

    assert (sides == 1).all()


def test_one_fifth_of_the_days_is_held_out(table):
    days = days_by_split(add_split(table))

    assert days["split"].value_counts().to_dict() == {TRAIN: 16, TEST: 4}


@pytest.mark.parametrize("seed", range(5))
def test_bands_are_balanced_although_the_days_differ(monkeypatch, seed):
    """Only every fourth day holds high repositories, so an unlucky draw would miss them."""
    monkeypatch.setattr(config, "RANDOM_STATE", seed)
    n_high = [20 if day % 4 == 0 else 0 for day in range(N_DAYS)]
    bands = [["high"] * n + ["low"] * (ROWS_PER_DAY - n) for n in n_high]
    table = pd.DataFrame({"created_day": range(N_DAYS), "popularity_band": bands})

    split = add_split(table.explode("popularity_band", ignore_index=True))

    share = (split["popularity_band"] == "high").groupby(split["split"]).mean()
    assert share[TEST] == pytest.approx(share[TRAIN])


def test_split_does_not_depend_on_the_order_of_the_rows(table):
    shuffled = table.sample(frac=1, random_state=1)

    pd.testing.assert_frame_equal(
        days_by_split(add_split(table)), days_by_split(add_split(shuffled))
    )


def test_list_of_days_counts_every_repository(table):
    days = days_by_split(add_split(table))

    assert days["repositories"].sum() == len(table)
    assert (days[["low", "medium", "high"]].sum(axis=1) == days["repositories"]).all()
