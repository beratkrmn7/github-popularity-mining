"""Building blocks for the slides: theme, layouts, text, charts and tables made with python-pptx.

Text may contain ``[[reference|format]]``. It is replaced by the stored number, and the reference
is remembered in ``Deck.quotes``. All other numbers count as typed by hand (``Deck.templates``).
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from lxml import etree
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_MARKER_STYLE, XL_TICK_MARK
from pptx.enum.dml import MSO_THEME_COLOR as THEME
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.opc.constants import RELATIONSHIP_TYPE
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

from src.quotes import lookup, render

EXACT = ".12g"  # format of the values behind a chart
QUOTE = re.compile(r"\[\[([^|\]]+)\|([^\]]+)\]\]")
Box = tuple[float, float, float, float]  # left, top, width, height in inches
WIDTH, HEIGHT, MARGIN = 13.333, 7.5, 0.6
FONTS = {"majorFont": "Cambria", "minorFont": "Calibri"}
COLORS = {
    "dk1": "191919",
    "lt1": "FFFFFF",
    "dk2": "10243E",
    "lt2": "EDF3FB",
    "accent1": "257DE0",
    "accent2": "F47230",
    "accent3": "0F4A96",
    "accent4": "85B8F3",
    "accent5": "5B6470",
    "accent6": "C2C2C2",
}
INK, WHITE, NAVY, PALE = THEME.TEXT_1, THEME.BACKGROUND_1, THEME.TEXT_2, THEME.BACKGROUND_2
BLUE, ORANGE, DARK_BLUE = THEME.ACCENT_1, THEME.ACCENT_2, THEME.ACCENT_3
LIGHT_BLUE, GRAY, LIGHT_GRAY = THEME.ACCENT_4, THEME.ACCENT_5, THEME.ACCENT_6
OPENING, CONTENT, CLOSING = "Title Slide", "Title Only", "Title and Content"


@dataclass
class Deck:
    """A presentation together with the numbers that it quotes and the text as it was written."""

    presentation: Presentation = field(default_factory=lambda: _empty_presentation())
    quotes: dict[str, str] = field(default_factory=dict)
    templates: list[str] = field(default_factory=list)
    slide: object = None

    def add_slide(self, layout: str, title: str, notes: str) -> None:
        self.slide = self.presentation.slides.add_slide(
            next(item for item in self.presentation.slide_layouts if item.name == layout)
        )
        self.slide.shapes.title.text = self.fill(title)
        self.slide.notes_slide.notes_text_frame.text = self.fill(" ".join(notes.split()))

    def fill(self, template: str) -> str:
        """Replace every quote by the stored number."""
        self.templates.append(template)

        def replace(match: re.Match[str]) -> str:
            shown = render(match[1], match[2])
            self.quotes[f"{match[1]}|{match[2]}"] = shown
            return shown

        return QUOTE.sub(replace, template)

    def number(self, ref: str) -> float:
        """Return a stored number for a chart and remember it."""
        self.quotes[f"{ref}|{EXACT}"] = render(ref, EXACT)
        return lookup(ref)

    def text(self, box: Box, paragraphs: str | Sequence[str], size: float = 18, *,
             color: THEME = INK, bold: bool = False, align: PP_ALIGN = PP_ALIGN.LEFT,
             anchor: MSO_ANCHOR = MSO_ANCHOR.TOP, gap: float = 8,
             url: str | None = None) -> None:  # fmt: skip
        """Add a text box. ``**words**`` are set in bold."""
        shape = self.slide.shapes.add_textbox(*map(Inches, box))
        self._write(shape.text_frame, paragraphs, size, color, bold, align, anchor, gap)
        if url:
            shape.click_action.hyperlink.address = url

    def card(self, box: Box, heading: str, paragraphs: str | Sequence[str], size: float = 16, *,
             fill: THEME = PALE, color: THEME = INK, heading_color: THEME = DARK_BLUE,
             heading_size: float = 20,
             anchor: MSO_ANCHOR = MSO_ANCHOR.MIDDLE) -> None:  # fmt: skip
        """Add a tinted card with a heading and text, as one shape."""
        shape = self.slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, *map(Inches, box))
        shape.adjustments[0] = 0.04
        shape.fill.solid()
        shape.fill.fore_color.theme_color = fill
        shape.line.fill.background()
        shape.shadow.inherit = False
        lines = [paragraphs] if isinstance(paragraphs, str) else list(paragraphs)
        frame = shape.text_frame
        self._write(frame, [heading, *lines], size, color, False, PP_ALIGN.LEFT, anchor, 6)
        frame.margin_left = frame.margin_right = Inches(0.2)
        frame.margin_top = frame.margin_bottom = Inches(0.15)
        for run in frame.paragraphs[0].runs:
            run.font.size, run.font.bold = Pt(heading_size), True
            run.font.color.theme_color = heading_color

    def _write(self, frame, paragraphs, size, color, bold, align, anchor, gap) -> None:
        frame.word_wrap, frame.vertical_anchor = True, anchor
        frame.margin_left = frame.margin_right = frame.margin_top = frame.margin_bottom = 0
        lines = [paragraphs] if isinstance(paragraphs, str) else paragraphs
        for i, line in enumerate(lines):
            paragraph = frame.paragraphs[0] if i == 0 else frame.add_paragraph()
            paragraph.alignment = align
            paragraph.space_after = Pt(gap if i < len(lines) - 1 else 0)
            for j, part in enumerate(self.fill(line).split("**")):
                if part:
                    run = paragraph.add_run()
                    run.text = part
                    run.font.size, run.font.bold = Pt(size), bold or j % 2 == 1
                    run.font.color.theme_color = color

    def bars(
        self,
        box: Box,
        title: str,
        refs: Mapping[str, str],
        colors: Sequence[THEME],
        spec: str,
        *,
        horizontal: bool = False,
        highest: float | None = None,
    ) -> None:
        """Add a native bar chart with one value per category and a label on every bar."""
        kind = XL_CHART_TYPE.BAR_CLUSTERED if horizontal else XL_CHART_TYPE.COLUMN_CLUSTERED
        chart = self._chart(kind, box, title, refs)
        plot = chart.plots[0]
        plot.gap_width, plot.vary_by_categories = 45, False
        for point, color in enumerate(colors):
            fill = plot.series[0].points[point].format.fill
            fill.solid()
            fill.fore_color.theme_color = color
        self._label(plot.series[0], refs, spec, XL_LABEL_POSITION.OUTSIDE_END, 16)
        chart.value_axis.minimum_scale = 0
        if highest is not None:
            chart.value_axis.maximum_scale = highest
        chart.category_axis.reverse_order = horizontal

    def line(
        self,
        box: Box,
        title: str,
        refs: Mapping[str, str],
        marked: str,
        spec: str,
        limits: tuple[float, float],
        below: Sequence[str] = (),
    ) -> None:
        """Add a native line chart with one highlighted point. Labels are above the points, or
        below them for the categories in ``below``, where the line would cross the label."""
        chart = self._chart(XL_CHART_TYPE.LINE_MARKERS, box, title, refs)
        series = chart.plots[0].series[0]
        series.smooth = False
        series.format.line.width = Pt(2.5)
        series.format.line.color.theme_color = BLUE
        for i, name in enumerate(refs):
            marker = series.points[i].marker
            marker.style, marker.size = XL_MARKER_STYLE.CIRCLE, 13 if name == marked else 8
            marker.format.fill.solid()
            marker.format.fill.fore_color.theme_color = ORANGE if name == marked else BLUE
            marker.format.line.fill.background()
        self._label(series, refs, spec, XL_LABEL_POSITION.ABOVE, 14)
        for name in below:
            point = series.points[list(refs).index(name)]
            point.data_label.position = XL_LABEL_POSITION.BELOW
        chart.value_axis.minimum_scale, chart.value_axis.maximum_scale = limits

    def _chart(self, kind, box: Box, title: str, refs: Mapping[str, str]):
        data = CategoryChartData()
        data.categories = [self.fill(name) for name in refs]
        data.add_series(self.fill(title), [self.number(ref) for ref in refs.values()])
        frame = self.slide.shapes.add_chart(kind, *map(Inches, box), data)
        _describe(frame, f"Chart: {title}")
        chart = frame.chart
        chart.has_legend, chart.has_title = False, True
        chart.chart_title.text_frame.text = self.fill(title)
        _font(chart.chart_title.text_frame.paragraphs[0].runs[0].font, 16, GRAY)
        axis = chart.category_axis
        _font(axis.tick_labels.font, 14, INK)
        axis.format.line.color.theme_color = LIGHT_GRAY
        axis.has_major_gridlines, axis.major_tick_mark = False, XL_TICK_MARK.NONE
        chart.value_axis.visible = chart.value_axis.has_major_gridlines = False
        return chart

    def _label(self, series, refs: Mapping[str, str], spec: str, position, size: float) -> None:
        """Label every point with fixed text, because PowerPoint would write numbers in the
        format of the local computer, for example 1.025 instead of 1,025."""
        for i, ref in enumerate(refs.values()):
            label = series.points[i].data_label
            label.position = position
            label.text_frame.text = self.fill(f"[[{ref}|{spec}]]")
            _font(label.text_frame.paragraphs[0].runs[0].font, size, INK, bold=True)

    def table(self, box: Box, rows: Sequence[Sequence[str]], widths: Sequence[float],
              size: float = 14, *, left: int = 1, fills: Mapping | None = None,
              row_height: float = 0.42) -> None:  # fmt: skip
        """Add a native table. The first ``left`` columns are left-aligned."""
        frame = self.slide.shapes.add_table(len(rows), len(rows[0]), *map(Inches, box))
        _describe(frame, "Table: " + ", ".join(self.fill(cell) for cell in rows[0] if cell))
        table = frame.table
        style = table._tbl.tblPr.find(qn("a:tableStyleId"))
        style.text = "{2D5ABB26-0587-4C30-8999-92F81FD0307C}"  # no style, no grid
        table.horz_banding = False
        for column, width in zip(table.columns, widths, strict=True):
            column.width = Inches(width)
        for i, row in enumerate(rows):
            table.rows[i].height = Inches(row_height)
            for j, value in enumerate(row):
                cell = table.cell(i, j)
                cell.vertical_anchor = MSO_ANCHOR.MIDDLE
                cell.margin_left = cell.margin_right = Inches(0.08)
                cell.margin_top = cell.margin_bottom = Inches(0.03)
                align = PP_ALIGN.LEFT if j < left else PP_ALIGN.CENTER
                paragraph = cell.text_frame.paragraphs[0]
                paragraph.alignment = align
                run = paragraph.add_run()
                run.text = self.fill(value)
                run.font.size, run.font.bold = Pt(size), i == 0
                run.font.color.theme_color = DARK_BLUE if i == 0 else INK
                fill = (fills or {}).get((i, j), PALE if i == 0 else None)
                if fill is None:
                    cell.fill.background()
                else:
                    cell.fill.solid()
                    cell.fill.fore_color.theme_color = fill
                    if fill in (BLUE, DARK_BLUE):
                        run.font.color.theme_color = WHITE

    def picture(self, path: Path, box: Box, description: str) -> None:
        """Add a picture inside the box, without changing its proportions."""
        shape = self.slide.shapes.add_picture(str(path), 0, 0)
        scale = min(Inches(box[2]) / shape.width, Inches(box[3]) / shape.height)
        shape.width, shape.height = round(shape.width * scale), round(shape.height * scale)
        shape.left = Inches(box[0]) + (Inches(box[2]) - shape.width) // 2
        shape.top = Inches(box[1]) + (Inches(box[3]) - shape.height) // 2
        _describe(shape, description)

    def square(self, left: float, top: float, side: float, color: THEME, name: str) -> None:
        shape = self.slide.shapes.add_shape(
            MSO_SHAPE.RECTANGLE, *map(Inches, (left, top, side, side))
        )
        shape.fill.solid()
        shape.fill.fore_color.theme_color = color
        shape.line.fill.background()
        shape.shadow.inherit = False
        shape.name = name


# --- Theme and layouts -----------------------------------------------------------------------


def _empty_presentation() -> Presentation:
    """Start from the python-pptx template: own theme, wide format and three layouts."""
    presentation = Presentation()
    presentation.slide_width, presentation.slide_height = Inches(WIDTH), Inches(HEIGHT)
    master = presentation.slide_master
    _set_theme(master)
    _set_title_style(master)
    for layout in list(presentation.slide_layouts):
        if layout.name not in (OPENING, CONTENT, CLOSING):
            presentation.slide_layouts.remove(layout)
    for holder in [master, *presentation.slide_layouts]:
        for shape in list(holder.placeholders):
            if shape.placeholder_format.type not in _TITLES:
                shape._element.getparent().remove(shape._element)
            else:
                _place(shape, (MARGIN, 0.45, WIDTH - 2 * MARGIN, 0.85))
    for layout in presentation.slide_layouts:
        if layout.name == CONTENT:
            _add_slide_number(layout)
        else:
            _make_dark(layout)
        if layout.name == OPENING:
            _place(layout.placeholders[0], (MARGIN, 1.5, 11.6, 1.9))
    return presentation


_TITLES = (1, 3)  # title, centred title


def _set_theme(master) -> None:
    part = master.part.part_related_by(RELATIONSHIP_TYPE.THEME)
    root = etree.fromstring(part.blob)
    root.set("name", "Repository popularity")
    for name, value in COLORS.items():
        color = root.find(f".//{qn('a:clrScheme')}/{qn(f'a:{name}')}")
        for child in list(color):
            color.remove(child)
        etree.SubElement(color, qn("a:srgbClr")).set("val", value)
    for name, font in FONTS.items():
        root.find(f".//{qn(f'a:{name}')}/{qn('a:latin')}").set("typeface", font)
    part._blob = etree.tostring(root, xml_declaration=True, encoding="UTF-8", standalone=True)


def _set_title_style(master) -> None:
    level = master._element.find(f".//{qn('p:titleStyle')}/{qn('a:lvl1pPr')}")
    level.set("algn", "l")
    run = level.find(qn("a:defRPr"))
    run.set("sz", "3600")
    run.set("b", "1")
    run.find(f"{qn('a:solidFill')}/{qn('a:schemeClr')}").set("val", "tx2")


def _make_dark(layout) -> None:
    layout.background.fill.solid()
    layout.background.fill.fore_color.theme_color = NAVY
    body = layout.placeholders[0]._element.find(qn("p:txBody"))
    style = body.find(qn("a:lstStyle"))
    for child in list(style):
        style.remove(child)
    level = etree.SubElement(style, qn("a:lvl1pPr"))
    run = etree.SubElement(level, qn("a:defRPr"))
    if layout.name == OPENING:
        run.set("sz", "5000")
    fill = etree.SubElement(run, qn("a:solidFill"))
    etree.SubElement(fill, qn("a:schemeClr")).set("val", "bg1")


def _place(shape, box: Box) -> None:
    shape.left, shape.top, shape.width, shape.height = map(Inches, box)
    frame = shape.text_frame
    frame.margin_left = frame.margin_right = 0
    frame.vertical_anchor = MSO_ANCHOR.MIDDLE


def _add_slide_number(layout) -> None:
    """Put the number on the layout, so that every content slide shows it."""
    number = (
        f'<p:sp xmlns:p="{_NS_P}" xmlns:a="{_NS_A}"><p:nvSpPr><p:cNvPr id="90" name="Number"/>'
        '<p:cNvSpPr txBox="1"/><p:nvPr userDrawn="1"/></p:nvSpPr><p:spPr><a:xfrm>'
        f'<a:off x="{Inches(11.93)}" y="{Inches(6.98)}"/>'
        f'<a:ext cx="{Inches(0.8)}" cy="{Inches(0.3)}"/></a:xfrm>'
        '<a:prstGeom prst="rect"><a:avLst/></a:prstGeom><a:noFill/></p:spPr>'
        '<p:txBody><a:bodyPr rIns="0"/><a:lstStyle/><a:p><a:pPr algn="r"/>'
        '<a:fld id="{B6F15528-21DE-4FAA-801E-634DDDAF4B2B}" type="slidenum">'
        '<a:rPr lang="en-GB" sz="1200"><a:solidFill><a:schemeClr val="accent5"/></a:solidFill>'
        "</a:rPr><a:t>#</a:t></a:fld></a:p></p:txBody></p:sp>"
    )
    layout.shapes._spTree.append(etree.fromstring(number))


_NS_P = "http://schemas.openxmlformats.org/presentationml/2006/main"
_NS_A = "http://schemas.openxmlformats.org/drawingml/2006/main"


# --- Small helpers ---------------------------------------------------------------------------


def _font(font, size: float, color: THEME, bold: bool = False) -> None:
    font.name, font.size, font.bold = "+mn-lt", Pt(size), bold
    font.color.theme_color = color


def _describe(shape, text: str) -> None:
    """Set the alternative text for screen readers."""
    shape._element.xpath(".//p:cNvPr")[0].set("descr", QUOTE.sub("", text))
