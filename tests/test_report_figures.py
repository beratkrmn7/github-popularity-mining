"""All figures of the report can be drawn from the stored files."""

import matplotlib.pyplot as plt

from src import report_figures
from src.features import NUMERIC_PREDICTORS


def test_every_numeric_predictor_has_a_short_name() -> None:
    assert set(report_figures.SHORT_NAMES) == set(NUMERIC_PREDICTORS)


def test_all_figures_of_the_report_are_drawn(tmp_path, monkeypatch) -> None:
    stored = {path.name for path in report_figures.FOLDER.glob("*.png")}
    monkeypatch.setattr(report_figures, "FOLDER", tmp_path)

    with plt.rc_context():  # the style of the figures must not reach other tests
        report_figures.draw_all()

    drawn = {path.name for path in tmp_path.glob("*.png")}
    assert drawn == stored
    assert all(path.stat().st_size > 5_000 for path in tmp_path.glob("*.png"))
