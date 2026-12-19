"""Where every text line sits in the PDF, and in the viewer's layout.

Knowing the line positions is what lets us "snap" a noisy gaze estimate to the
line the person is actually reading.
"""
from __future__ import annotations

from dataclasses import dataclass

import pymupdf


@dataclass(frozen=True)
class TextLine:
    page: int
    x0: float
    y0: float
    x1: float
    y1: float   # PDF points, origin top-left of the page


@dataclass(frozen=True)
class LayoutLine:
    """A text line in the viewer's continuous layout (pixels, pages stacked vertically)."""

    id: int            # position in reading order across the whole document
    page: int
    x0: float
    y0: float
    x1: float
    y1: float
    last_on_page: bool

    @property
    def cx(self) -> float:
        return (self.x0 + self.x1) / 2

    @property
    def cy(self) -> float:
        return (self.y0 + self.y1) / 2

    @property
    def width(self) -> float:
        return self.x1 - self.x0

    @property
    def height(self) -> float:
        return self.y1 - self.y0


def extract_page_lines(page: pymupdf.Page, page_no: int, min_width: float = 20.0) -> list[TextLine]:
    out: list[TextLine] = []
    data = page.get_text("dict")
    for block in data["blocks"]:
        if block.get("type") != 0:
            continue
        for line in block["lines"]:
            dx, dy = line.get("dir", (1, 0))
            if abs(dy) > 0.1:          # skip rotated / vertical text
                continue
            text = "".join(s["text"] for s in line["spans"]).strip()
            if not text:
                continue
            x0, y0, x1, y1 = line["bbox"]
            if x1 - x0 < min_width:   # page numbers, stray symbols
                continue
            out.append(TextLine(page_no, x0, y0, x1, y1))
    return _merge_same_row(out)


def _merge_same_row(lines: list[TextLine]) -> list[TextLine]:
    """PDFs often split one visual line into several pieces; join pieces on the same row
    when they are close horizontally (but keep separate columns apart)."""
    merged: list[TextLine] = []
    for ln in lines:
        if merged:
            p = merged[-1]
            same_row = abs((p.y0 + p.y1) / 2 - (ln.y0 + ln.y1) / 2) < 0.5 * (p.y1 - p.y0)
            close = 0 <= ln.x0 - p.x1 < 3 * (p.y1 - p.y0)
            if same_row and close:
                merged[-1] = TextLine(p.page, p.x0, min(p.y0, ln.y0), ln.x1, max(p.y1, ln.y1))
                continue
        merged.append(ln)
    return merged


def extract_lines(doc: pymupdf.Document) -> list[list[TextLine]]:
    return [extract_page_lines(doc[i], i) for i in range(doc.page_count)]


def build_layout(lines_per_page: list[list[TextLine]], page_rects: list[tuple[float, float, float]],
                 zoom: float) -> list[LayoutLine]:
    """page_rects: (x_offset, y_offset, _) of each page in the layout, in pixels."""
    out: list[LayoutLine] = []
    for page_no, lines in enumerate(lines_per_page):
        ox, oy, _ = page_rects[page_no]
        for i, ln in enumerate(lines):
            out.append(LayoutLine(
                id=len(out), page=page_no,
                x0=ox + ln.x0 * zoom, y0=oy + ln.y0 * zoom,
                x1=ox + ln.x1 * zoom, y1=oy + ln.y1 * zoom,
                last_on_page=(i == len(lines) - 1),
            ))
    return out
