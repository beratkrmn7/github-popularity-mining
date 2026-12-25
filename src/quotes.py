"""Look up numbers in the stored tables, so that the report and the slides never type a result."""

from __future__ import annotations

import json
from functools import cache

import pandas as pd

from src import config

FACTS = "facts"
MINUS = "\N{MINUS SIGN}"


def render(ref: str, spec: str) -> str:
    """Look up a reference and format its value. Uses a real minus sign."""
    return format(lookup(ref), spec).replace("-", MINUS)


def lookup(ref: str) -> float:
    """Return one stored number.

    ``facts:name``, ``table:row:column`` for a CSV file, or ``file.json:a.b`` for a JSON file.
    """
    name, _, rest = ref.partition(":")
    if name == FACTS:
        return float(_table("report_facts").loc[rest, "value"])
    if name.endswith(".json"):
        value = json.loads((config.TABLES_DIR / name).read_text(encoding="utf-8"))
        for key in rest.split("."):
            value = value[key]
        return float(value)
    row, _, column = rest.rpartition(":")
    return float(_table(name).loc[row, column])


@cache
def _table(name: str) -> pd.DataFrame:
    table = pd.read_csv(config.TABLES_DIR / f"{name}.csv", index_col=0)
    return table.set_axis(table.index.astype(str))
