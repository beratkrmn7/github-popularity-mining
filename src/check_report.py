"""Compare every number in report/report.pdf with the stored tables.

The numbers of the report come from three places, and each is checked in its own way:

1. Quoted results: read again from the stored files, without the code that built the report.
2. Cells of the result tables: compared one by one with the stored value that belongs under this
   header and in this row (``src.check_tables``).
3. Numbers typed by hand (dates, seeds, limits): each must be listed in report/fixed_numbers.csv
   with its number of uses and its meaning.

Finally the text of the PDF must not contain any other number. Run from the project root:

    python -m src.check_report
"""

from __future__ import annotations

import csv
import io
import json
import re
from collections import Counter
from collections.abc import Iterable, Mapping
from pathlib import Path

import typst
from pypdf import PdfReader

from src import config
from src.build_report import GENERATED, PDF, REPORT_DIR, SOURCE
from src.check_tables import check_tables
from src.cover import read_cover

FIXED_NUMBERS = REPORT_DIR / "fixed_numbers.csv"
CHECKED = REPORT_DIR / "number_check.csv"
NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
FIRST_APPENDIX = "Appendix A. "
BODY_PAGES = range(8, 16)


def main() -> None:
    generated = json.loads(GENERATED.read_text(encoding="utf-8"))
    source = SOURCE.read_text(encoding="utf-8")
    quoted = check_quotes(generated["values"])
    problems = [
        *(f"{row['reference']}: shown {row['shown']}" for row in quoted if row["agrees"] == "no"),
        *check_tables(generated["tables"], source),
        *check_typed(numbers(typed_text()), read_fixed(FIXED_NUMBERS)),
        *check_pdf(PDF, generated, with_cover(read_fixed(FIXED_NUMBERS))),
        *check_labels(source),
    ]
    write_rows(CHECKED, quoted)
    cells = sum(len(row) for rows in generated["tables"].values() for row in rows)
    print(f"{len(quoted)} quoted results, {cells} table cells, {len(problems)} problems")
    if problems:
        raise SystemExit("\n".join(problems))


def check_quotes(values: Mapping[str, str]) -> list[dict[str, str]]:
    """Read every quoted result again and compare it with the text that is shown."""
    rows = []
    for key, shown in values.items():
        reference, _, spec = key.rpartition("|")
        stored = read_again(reference)
        expected = format(float(stored), spec).replace("-", "\N{MINUS SIGN}")
        agrees = "yes" if expected == shown else "no"
        rows.append({"reference": reference, "shown": shown, "stored": stored, "agrees": agrees})
    return rows


def read_again(reference: str) -> str:
    """Find a stored value with the csv module only."""
    name, _, rest = reference.partition(":")
    if name.endswith(".json"):
        value = json.loads((config.TABLES_DIR / name).read_text(encoding="utf-8"))
        for key in rest.split("."):
            value = value[key]
        return str(value)
    if name == "facts":
        name, rest = "report_facts", f"{rest}:value"
    row_name, _, column = rest.rpartition(":")
    with (config.TABLES_DIR / f"{name}.csv").open(encoding="utf-8", newline="") as file:
        header, *rows = csv.reader(file)
    found = [row[header.index(column)] for row in rows if row[0] == row_name]
    if len(found) != 1:
        raise ValueError(f"{reference} matches {len(found)} stored values instead of one")
    return found[0]


def typed_text() -> str:
    """Return the text of a version of the report that leaves out everything looked up."""
    pdf = typst.compile(SOURCE, root=config.PROJECT_ROOT, sys_inputs={"typed-only": "yes"})
    return without_references(pdf_text(io.BytesIO(pdf)))


def check_typed(typed: Counter[str], fixed: Mapping[str, int]) -> list[str]:
    """Compare the numbers typed by hand with the reviewed list."""
    return [
        f"typed number {number}: used {typed[number]} times, listed for {fixed.get(number, 0)}"
        for number in sorted(typed.keys() | fixed.keys())
        if typed[number] != fixed.get(number, 0)
    ]


def check_pdf(pdf: Path, generated: Mapping, fixed: Mapping[str, int]) -> list[str]:
    """The text of the finished PDF may only contain numbers that passed the other checks."""
    text = without_references(pdf_text(pdf))
    pages = len(PdfReader(pdf).pages)
    for label in (r"(?:Table|Figure|Section)\s\d+(?:\.\d+)?", r"Page \d+ of \d+", r"\[\d+\]",
                  r"(?m)^\d(?:\.\d)? (?=[A-Z])"):  # fmt: skip
        text = re.sub(label, " ", text)
    cells = (cell for rows in generated["tables"].values() for row in rows for cell in row)
    known = numbers(" ".join([*generated["values"].values(), *cells])) + Counter(fixed)
    unknown = sorted(numbers(text).keys() - known.keys())
    body = body_pages(pdf)
    problems = [f"unknown number in the PDF: {number}" for number in unknown]
    if body not in BODY_PAGES:
        problems.append(f"{body} of {pages} pages come before the appendices")
    return problems


def check_labels(source: str) -> list[str]:
    """Every figure and table must be mentioned in the text."""
    labels = re.findall(r"<((?:fig|tab)-[\w-]+)>", source)
    return [f"{label} is never mentioned" for label in labels if f"@{label}" not in source]


def body_pages(pdf: Path) -> int:
    """Number of pages before the appendices, references included."""
    pages = PdfReader(pdf).pages
    starts = [i for i, page in enumerate(pages) if FIRST_APPENDIX in page.extract_text()]
    return starts[0]


def without_references(text: str) -> str:
    before, _, rest = text.partition("\nReferences\n")
    return before + "\n" + rest[rest.find(FIRST_APPENDIX) :]


def pdf_text(pdf: Path | io.BytesIO) -> str:
    return "\n".join(page.extract_text() for page in PdfReader(pdf).pages)


def numbers(text: str) -> Counter[str]:
    return Counter(NUMBER.findall(text))


def read_fixed(path: Path) -> dict[str, int]:
    with path.open(encoding="utf-8", newline="") as file:
        return {row["number"]: int(row["times"]) for row in csv.DictReader(file)}


def with_cover(fixed: Mapping[str, int]) -> Counter[str]:
    """Add the numbers of the cover details, such as a course code or a date."""
    return Counter(fixed) + numbers(" ".join(read_cover().values()))


def write_rows(path: Path, rows: Iterable[Mapping[str, str]]) -> None:
    rows = list(rows)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
