"""The slides may only show numbers that agree with the stored tables."""

import pytest
from pptx import Presentation
from pptx.util import Pt

from src import build_slides, check_slides
from src.check_report import check_quotes, check_typed, read_fixed, with_cover
from src.slide_kit import Deck

SMALLEST_TEXT = Pt(14)
needs_slides = pytest.mark.skipif(
    not build_slides.SLIDES.exists(), reason="run python -m src.build_slides first"
)


@pytest.fixture(scope="module")
def deck() -> Deck:
    return build_slides.build()


def test_fill_replaces_quotes_and_remembers_them() -> None:
    deck = Deck()

    text = deck.fill("We have [[facts:rows|,.0f]] rows and seed 42")

    assert text == "We have 37,793 rows and seed 42"
    assert deck.quotes == {"facts:rows|,.0f": "37,793"}
    assert check_slides.typed_numbers(deck) == {"42": 1}


def test_last_slide_links_to_project(deck: Deck) -> None:
    repository = "github.com/beratkrmn7/github-popularity-mining"
    shapes = deck.presentation.slides[-1].shapes
    links = [s for s in shapes if s.has_text_frame and repository in s.text]
    assert len(links) == 1
    assert links[0].click_action.hyperlink.address == f"https://{repository}"


def test_every_quoted_number_agrees_with_its_table(deck: Deck) -> None:
    assert all(row["agrees"] == "yes" for row in check_quotes(deck.quotes))


def test_typed_numbers_are_on_the_reviewed_list(deck: Deck) -> None:
    fixed = with_cover(read_fixed(check_slides.FIXED_NUMBERS))

    assert check_typed(check_slides.typed_numbers(deck), fixed) == []


@needs_slides
def test_saved_slides_are_current_and_have_the_right_length(deck: Deck) -> None:
    fixed = with_cover(read_fixed(check_slides.FIXED_NUMBERS))

    assert check_slides.check_file(build_slides.SLIDES, deck, fixed) == []


@needs_slides
def test_every_slide_has_a_title_and_notes_and_readable_text() -> None:
    presentation = Presentation(str(build_slides.SLIDES))

    for slide in presentation.slides:
        assert slide.shapes.title.text
        assert not slide.shapes.title.text.endswith(".")
        assert len(slide.notes_slide.notes_text_frame.text.split()) > 60
        sizes = [
            run.font.size
            for shape in slide.shapes
            if shape.has_text_frame
            for paragraph in shape.text_frame.paragraphs
            for run in paragraph.runs
            if run.font.size
        ]
        assert min(sizes, default=SMALLEST_TEXT) >= SMALLEST_TEXT


@needs_slides
def test_shapes_stay_on_the_slide() -> None:
    presentation = Presentation(str(build_slides.SLIDES))

    for slide in presentation.slides:
        for shape in slide.shapes:
            assert shape.left >= 0 and shape.top >= 0
            assert shape.left + shape.width <= presentation.slide_width
            assert shape.top + shape.height <= presentation.slide_height
