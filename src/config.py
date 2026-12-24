"""Project constants. Population, thresholds and sampling values are fixed in docs/PROPOSAL.md."""

from __future__ import annotations

from datetime import date
from pathlib import Path

RANDOM_STATE = 42

# Population and target (docs/PROPOSAL.md, sections 2 and 3)
POPULATION_START = date(2019, 1, 1)
POPULATION_END = date(2025, 12, 31)
MIN_STARS = 10
MEDIUM_MIN_STARS = 100
HIGH_MIN_STARS = 1_000

# Sampling: a fixed number of days (docs/PROPOSAL.md, section 4 and Amendment 1)
SAMPLED_DAYS = 60

# GitHub Search API (docs/ETHICS.md, sections 3 and 4)
SEARCH_URL = "https://api.github.com/search/repositories"
API_VERSION = "2026-03-10"
USER_AGENT = "data-mining-course-collector/1.0"
RESULTS_PER_PAGE = 100
MAX_RESULTS_PER_QUERY = 1_000
MAX_SEARCHES_PER_MINUTE = 25
MIN_INTERVAL_S = 60 / MAX_SEARCHES_PER_MINUTE
TIMEOUT_S = (10, 60)  # connect, read
MAX_ATTEMPTS = 4
BACKOFF_BASE_S = 5
MIN_COOLDOWN_S = 60

# Files
PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"
TABLES_DIR = PROJECT_ROOT / "reports" / "tables"
