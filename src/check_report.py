"""Compare every number in report/report.pdf with the stored tables.

The numbers of the report come from three places, and each is checked in its own way:

1. Quoted results: read again from the stored files, without the code that built the report.
2. Cells of the result tables: a stored number that rounds to the cell must exist in its file.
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

FIXED_NUMBERS = REPORT_DIR / "fixed_numbers.csv"
CHECKED = REPORT_DIR / "number_check.csv"
NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
SCALES = (1, 100, 1 / 1000)  # shares shown in percent, and kilobytes shown as megabytes
FIRST_APPENDIX = "Appendix A. "
BODY_PAGES = range(8, 16)
TABLE_SOURCES = {
    "descriptives": ["descriptives_all.csv"],
    "frequencies": ["frequencies.csv"],
    "normality": ["normality.csv"],
    "outliers": ["outliers.csv"],
    "features": ["modelling_features.csv"],
    "clusters": ["cluster_profiles.csv", "cluster_categories.csv"],
    "cluster_scores": ["clustering_k.csv"],
    "cluster_sensitivity": ["clustering_sensitivity.csv"],
    "comparison": ["cv_summary.csv", "training_time.csv"],
    "band_scores": ["cv_summary.csv"],
    "variants": ["cv_summary.csv"],
    "grids": ["search_results.csv"],
    "years": ["cv_by_year.csv"],
    "importance": ["permutation_importance_summary.csv"],
    "test_result": ["test_scores.csv", "cv_summary.csv", "report_facts.csv"],
    "high_errors": ["cv_high_band_errors.csv", "test_high_band_errors.csv"],
    "anomaly_methods": ["anomaly_groups.csv", "anomaly_patterns.csv"],
    "anomaly_agreement": ["anomaly_agreement.csv", "anomaly_sensitivity.csv"],
    "anomaly_check": ["anomaly_check_by_change.csv"],
    "anomaly_examples": ["anomaly_examples.csv"],
}


def main() -> None:
    generated = json.loads(GENERATED.read_text(encoding="utf-8"))
    quoted = check_quotes(generated["values"])
    problems = [
        *(f"{row['reference']}: shown {row['shown']}" for row in quoted if row["agrees"] == "no"),
        *check_tables(generated["tables"]),
        *check_typed(numbers(typed_text()), read_fixed(FIXED_NUMBERS)),
        *check_pdf(PDF, generated, read_fixed(FIXED_NUMBERS)),
        *check_labels(SOURCE.read_text(encoding="utf-8")),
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


def check_tables(tables: Mapping[str, list[list[str]]]) -> list[str]:
    """Every number in a cell must be a rounded number of the file behind the table."""
    problems = []
    for name, rows in tables.items():
        stored = [value for file in TABLE_SOURCES[name] for value in stored_numbers(file)]
        cells = {number for row in rows for cell in row for number in numbers_in_cell(cell)}
        problems += [f"table {name}: {cell} is not stored" for cell in sorted(cells)
                     if not any(rounds_to(value * scale, cell) for value in stored
                                for scale in SCALES)]  # fmt: skip
    return problems


def numbers_in_cell(cell: str) -> list[str]:
    """Return the numbers of a cell. Powers of ten are written out, names are left alone."""
    powers = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹", "0123456789")
    match = re.fullmatch(r"([\d.]+)\N{MULTIPLICATION SIGN}10([⁰¹²³⁴⁵⁶⁷⁸⁹]+)", cell)
    if match:
        return [f"{match[1]}e{match[2].translate(powers)}"]
    return re.findall(r"(?<![\w-])\N{MINUS SIGN}?\d+(?:[.,]\d+)*(?![\w-])", cell)


def rounds_to(value: float, shown: str) -> bool:
    """Tell whether a stored value is shown correctly at the precision of the cell."""
    text = shown.replace(",", "").replace("\N{MINUS SIGN}", "-")
    digits, _, power = text.partition("e")
    decimals = len(digits.partition(".")[2])
    unit = 10.0 ** (int(power or 0) - decimals)
    return abs(value - float(text)) <= unit / 2 * (1 + 1e-9)


def stored_numbers(file: str) -> list[float]:
    text = (config.TABLES_DIR / file).read_text(encoding="utf-8")
    cells = [cell for row in csv.reader(io.StringIO(text)) for cell in row]
    found = [match for cell in cells for match in re.findall(r"-?\d+(?:\.\d+)?(?:e-?\d+)?", cell)]
    return [float(value) for value in found]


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


def write_rows(path: Path, rows: Iterable[Mapping[str, str]]) -> None:
    rows = list(rows)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
