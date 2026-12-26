"""Compare every number on the slides and in the speaker notes with the stored tables.

It uses the same three rules as ``src.check_report``. Run from the project root:

    python -m src.check_slides
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterator
from pathlib import Path

from pptx import Presentation

from src.build_report import REPORT_DIR
from src.build_slides import SLIDES, build
from src.check_report import (
    check_quotes,
    check_typed,
    numbers,
    read_fixed,
    with_cover,
    write_rows,
)
from src.slide_kit import QUOTE, Deck

FIXED_NUMBERS = REPORT_DIR / "slides_fixed_numbers.csv"
CHECKED = REPORT_DIR / "slides_number_check.csv"
SLIDES_ALLOWED = range(9, 13)
WORDS_PER_MINUTE = 125  # calm speech in a second language
MINUTES_ALLOWED = (8, 10)


def main() -> None:
    deck = build()
    quoted = check_quotes(deck.quotes)
    fixed = with_cover(read_fixed(FIXED_NUMBERS))
    problems = [
        *(f"{row['reference']}: shown {row['shown']}" for row in quoted if row["agrees"] == "no"),
        *check_typed(typed_numbers(deck), fixed),
        *check_file(SLIDES, deck, fixed),
    ]
    write_rows(CHECKED, quoted)
    print(f"{len(quoted)} quoted results, {minutes(SLIDES):.1f} minutes, {len(problems)} problems")
    if problems:
        raise SystemExit("\n".join(problems))


def typed_numbers(deck: Deck) -> Counter[str]:
    """Return the numbers that are written in the templates outside of quotes."""
    return numbers("\n".join(QUOTE.sub(" ", text) for text in deck.templates))


def check_file(path: Path, deck: Deck, fixed: dict[str, int]) -> list[str]:
    """The saved file must show exactly the numbers of a fresh build, and nothing else."""
    presentation = Presentation(str(path))
    shown = numbers("\n".join(all_text(presentation)))
    fresh = numbers("\n".join(all_text(deck.presentation)))
    known = numbers(" ".join(deck.quotes.values())) + Counter(fixed)
    problems = [f"unknown number: {number}" for number in sorted(shown.keys() - known.keys())]
    if shown != fresh or chart_values(presentation) != chart_values(deck.presentation):
        problems.append("the saved slides are older than the stored tables")
    if len(presentation.slides) not in SLIDES_ALLOWED:
        problems.append(f"{len(presentation.slides)} slides")
    low, high = MINUTES_ALLOWED
    if not low <= minutes(path) <= high:
        problems.append(f"the notes take {minutes(path):.1f} minutes")
    return problems


def all_text(presentation: Presentation) -> Iterator[str]:
    """Yield the text of all shapes, tables, charts and notes."""
    for slide in presentation.slides:
        yield slide.notes_slide.notes_text_frame.text
        for shape in slide.shapes:
            if shape.has_text_frame:
                yield shape.text_frame.text
            elif shape.has_table:
                yield from (cell.text for row in shape.table.rows for cell in row.cells)
            elif shape.has_chart:
                yield from shape.chart._chartSpace.xpath(".//a:t/text()")
                yield from shape.chart.plots[0].categories


def chart_values(presentation: Presentation) -> list[tuple[float, ...]]:
    return [
        tuple(shape.chart.plots[0].series[0].values)
        for slide in presentation.slides
        for shape in slide.shapes
        if shape.has_chart
    ]


def minutes(path: Path) -> float:
    notes = (slide.notes_slide.notes_text_frame.text for slide in Presentation(str(path)).slides)
    return sum(len(text.split()) for text in notes) / WORDS_PER_MINUTE


if __name__ == "__main__":
    main()
