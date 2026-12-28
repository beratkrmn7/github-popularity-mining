"""The README and project documentation must point to existing files and quote stored results."""

import json
import re
from pathlib import Path

import pytest

from src.quotes import render

ROOT = Path(__file__).resolve().parents[1]
LINK = re.compile(r"\]\((?!https?://|#)([^)#]+)\)")


@pytest.mark.parametrize(
    "name",
    [
        "README.md",
        "docs/COLLECTION_LOG.md",
        "docs/ETHICS.md",
        "docs/DATA_DICTIONARY.md",
    ],
)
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


def test_the_ethics_document_quotes_the_stored_uniqueness() -> None:
    text = (ROOT / "docs" / "ETHICS.md").read_text(encoding="utf-8")
    stored = json.loads((ROOT / "data" / "shared" / "shared_metadata.json").read_text("utf-8"))
    quoted = re.findall(r"\| ([\d.]+)% \|", text)

    assert quoted == [f"{share:.1f}" for share in stored["unique_rows_percent"].values()]


def test_the_banner_of_the_proposal_counts_the_amendments() -> None:
    text = (ROOT / "docs" / "PROPOSAL.md").read_text(encoding="utf-8")
    amendments = re.findall(r"(?m)^## Amendment (\d)", text)

    links = re.findall(r"\(#amendment-(\d)-", text)

    assert amendments == ["1", "2", "3", "4", "5", "6"]
    assert links == amendments
    assert "**Amended six times.**" in text


@pytest.mark.parametrize("name", ["README.md", "report/report.typ", "src/build_slides.py"])
def test_the_test_days_are_not_called_unseen(name: str) -> None:
    """They were part of the descriptive statistics and of the owner comparison."""
    text = (ROOT / name).read_text(encoding="utf-8").lower()

    assert not re.search(r"\bunseen\b|\buntouched\b|never seen", text)
