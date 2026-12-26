"""Cover details of the report and the first slide.

They are personal, so they are read from report/cover.json. Git ignores this file, and also the
finished report and slides that show the details. An empty field is left out, for example:

    {"Course": "", "Instructor": "", "Prepared by": "", "Section": "", "Due date": ""}
"""

from __future__ import annotations

import json
from pathlib import Path

from src import config

COVER = config.PROJECT_ROOT / "report" / "cover.json"
FIELDS = ("Course", "Instructor", "Prepared by", "Section", "Due date")


def read_cover(path: Path | None = None) -> dict[str, str]:
    """Return the filled fields in the order of ``FIELDS``, or nothing if there is no file."""
    path = path or COVER
    if not path.exists():
        return {}
    details = json.loads(path.read_text(encoding="utf-8"))
    unknown = set(details) - set(FIELDS)
    if unknown:
        raise ValueError(f"unknown fields in {path.name}: {sorted(unknown)}, use {FIELDS}")
    return {name: details[name].strip() for name in FIELDS if details.get(name, "").strip()}
