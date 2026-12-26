"""Cover details are optional, come from a local file and never enter Git."""

import json
import subprocess

import pytest

from src import build_report, build_slides, check_report, cover

DETAILS = {
    "Due date": "1 January 2030",
    "Course": "Example Course (ABC 1234)",
    "Instructor": "Example Instructor",
    "Prepared by": "Example Student, 987654321",
    "Section": "",
}


@pytest.fixture
def filled(tmp_path, monkeypatch) -> None:
    path = tmp_path / "cover.json"
    path.write_text(json.dumps(DETAILS), encoding="utf-8")
    monkeypatch.setattr(cover, "COVER", path)


def test_a_missing_file_gives_no_details(tmp_path) -> None:
    assert cover.read_cover(tmp_path / "cover.json") == {}


def test_empty_fields_are_left_out_and_the_order_is_fixed(filled) -> None:
    assert list(cover.read_cover()) == ["Course", "Instructor", "Prepared by", "Due date"]


def test_an_unknown_field_is_an_error(tmp_path) -> None:
    path = tmp_path / "cover.json"
    path.write_text('{"Teacher": "Example"}', encoding="utf-8")

    with pytest.raises(ValueError, match="Teacher"):
        cover.read_cover(path)


def test_details_appear_in_the_report_and_pass_its_check(filled, tmp_path, monkeypatch) -> None:
    pdf = tmp_path / "report.pdf"
    monkeypatch.setattr(build_report, "PDF", pdf)
    generated = json.loads(build_report.GENERATED.read_text(encoding="utf-8"))
    fixed = check_report.read_fixed(check_report.FIXED_NUMBERS)

    build_report.compile_pdf()

    text = check_report.pdf_text(pdf)
    assert all(value in text for value in DETAILS.values())
    assert "Section" not in text.partition("Abstract")[0]
    assert check_report.check_pdf(pdf, generated, check_report.with_cover(fixed)) == []


def test_details_appear_on_the_first_slide(filled) -> None:
    slide = build_slides.build().presentation.slides[0]

    text = "\n".join(shape.text_frame.text for shape in slide.shapes if shape.has_text_frame)

    assert all(value in text for value in DETAILS.values())


@pytest.mark.parametrize("path", [cover.COVER, build_report.PDF, build_slides.SLIDES])
def test_personal_files_are_ignored_by_git(path) -> None:
    result = subprocess.run(["git", "check-ignore", "-q", "--no-index", path], cwd=path.parent)

    assert result.returncode == 0
