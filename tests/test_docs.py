"""The README and the checklist must point to existing files and quote stored results."""

import re
from pathlib import Path

import pytest

from src.quotes import render

ROOT = Path(__file__).resolve().parents[1]
LINK = re.compile(r"\]\((?!https?://|#)([^)#]+)\)")


@pytest.mark.parametrize("name", ["README.md", "docs/SUBMISSION_CHECKLIST.md"])
def test_links_point_to_existing_files(name: str) -> None:
    path = ROOT / name
    targets = LINK.findall(path.read_text(encoding="utf-8"))

    missing = [target for target in targets if not (path.parent / target).exists()]

    assert targets
    assert missing == []


def test_every_command_of_the_readme_exists() -> None:
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    modules = set(re.findall(r"python -m src\.(\w+)", text))
    notebooks = set(re.findall(r"notebooks/(\w+)\.ipynb", text))

    assert all((ROOT / "src" / f"{name}.py").exists() for name in modules)
    assert notebooks == {path.stem for path in (ROOT / "notebooks").glob("*.ipynb")}


def test_the_readme_quotes_stored_results() -> None:
    text = (ROOT / "README.md").read_text(encoding="utf-8")

    for ref, spec in (
        ("facts:rows", ",.0f"),
        ("test_scores:macro_f1:value", ".3f"),
        ("test_scores:recall_high:value", ".0%"),
        ("facts:always_low_macro_f1", ".3f"),
    ):
        assert render(ref, spec) in text
