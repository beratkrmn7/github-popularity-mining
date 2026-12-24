"""Sampling design of docs/PROPOSAL.md, section 4: which days to collect and when to stop."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, replace
from datetime import date, timedelta

from src import config

HOURS_PER_DAY = 24


@dataclass(frozen=True)
class TimeSlice:
    """Whole hours of one UTC day. ``end_hour`` is exclusive."""

    day: date
    start_hour: int = 0
    end_hour: int = HOURS_PER_DAY

    @property
    def label(self) -> str:
        return f"{self.day}_{self.start_hour:02d}-{self.end_hour:02d}"

    @property
    def query(self) -> str:
        first = f"{self.day}T{self.start_hour:02d}:00:00Z"
        last = f"{self.day}T{self.end_hour - 1:02d}:59:59Z"
        return f"is:public stars:>={config.MIN_STARS} created:{first}..{last}"

    def halves(self) -> tuple[TimeSlice, TimeSlice]:
        if self.end_hour - self.start_hour < 2:
            raise ValueError(f"{self.label} is one hour long and cannot be split.")
        middle = (self.start_hour + self.end_hour) // 2
        return replace(self, end_hour=middle), replace(self, start_hour=middle)


def draw_days(n_days: int, seed: int) -> tuple[date, ...]:
    """Draw distinct random days in blocks. Each block holds one day from every year."""
    # Reproducible sampling, not cryptography.
    rng = random.Random(seed)  # nosec B311
    years = range(config.POPULATION_START.year, config.POPULATION_END.year + 1)
    n_blocks = math.ceil(n_days / len(years))
    draws = {year: rng.sample(_days_in_year(year), n_blocks) for year in years}
    ordered = [
        draws[year][block] for block in range(n_blocks) for year in rng.sample(years, len(years))
    ]
    return tuple(ordered[:n_days])


def is_quota_met(n_records: int, n_high: int) -> bool:
    """Stopping rule, checked after each complete day."""
    return n_records >= config.MIN_RECORDS and n_high >= config.MIN_HIGH_RECORDS


def _days_in_year(year: int) -> tuple[date, ...]:
    first = date(year, 1, 1)
    n_days = (date(year + 1, 1, 1) - first).days
    return tuple(first + timedelta(days=offset) for offset in range(n_days))
