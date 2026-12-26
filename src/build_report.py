"""Build report/report.pdf from report/report.typ and the stored tables.

No result is typed by hand. The text refers to a cell of a stored table, for example
``#val("test_scores:macro_f1:value", ".3f")``. This script looks up every reference, writes the
formatted values to report/generated.json and compiles the report. Run from the project root:

    python -m src.build_report          # draw the figures and build the report
    python -m src.build_report --text   # keep the figures and only update text and tables
"""

from __future__ import annotations

import argparse
import json
import re

import typst

from src import config, report_tables
from src.cover import read_cover
from src.quotes import render

REPORT_DIR = config.PROJECT_ROOT / "report"
SOURCE = REPORT_DIR / "report.typ"
GENERATED = REPORT_DIR / "generated.json"
PDF = REPORT_DIR / "report.pdf"
SHORTCUTS = {"num": ",.0f", "pct": ".1f"}  # Typst functions with a fixed format


def main() -> None:
    parser = argparse.ArgumentParser(description="Build report/report.pdf.")
    parser.add_argument("--text", action="store_true", help="do not draw the figures again")
    if not parser.parse_args().text:
        draw_figures()
    write_values()
    compile_pdf()
    print(f"{PDF.name} written")


def draw_figures() -> None:
    import matplotlib

    matplotlib.use("Agg")
    from src.report_figures import draw_all

    print(f"{len(draw_all())} figures drawn")


def write_values() -> None:
    """Look up every reference of the report and write the formatted values and tables."""
    text = SOURCE.read_text(encoding="utf-8")
    values = {f"{ref}|{spec}": render(ref, spec) for ref, spec in references(text)}
    content = {"values": dict(sorted(values.items())), "tables": report_tables.build_all()}
    GENERATED.write_text(
        json.dumps(content, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n"
    )


def compile_pdf() -> None:
    cover = json.dumps(list(read_cover().items()))
    typst.compile(SOURCE, output=PDF, root=config.PROJECT_ROOT, sys_inputs={"cover": cover})


def references(text: str) -> list[tuple[str, str]]:
    """Return every (reference, format) in a Typst text."""
    explicit = re.findall(r'\bval\(\s*"([^"]+)",\s*"([^"]+)"\s*\)', text)
    short = re.findall(r'\b(num|pct)\("([^"]+)"\)', text)
    return [*explicit, *((ref, SHORTCUTS[name]) for name, ref in short)]


if __name__ == "__main__":
    main()
