"""The PDF view: pages stacked vertically, smooth animated scrolling, line highlight."""
from __future__ import annotations

from collections import OrderedDict

import pymupdf
from PySide6.QtCore import QEasingCurve, QPointF, QPropertyAnimation, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import QScrollArea, QWidget

from ..controller import Mode
from ..pdf_layout import LayoutLine, TextLine, build_layout

GAP = 16
MARGIN = 30
MAX_PAGE_W = 1000
HIGHLIGHT = QColor(242, 165, 65, 70)
GAZE_DOT = QColor(14, 159, 142, 200)


class PagesWidget(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.doc: pymupdf.Document | None = None
        self.zoom = 1.0
        self.rects: list[QRectF] = []
        self.highlight: LayoutLine | None = None
        self.gaze: QPointF | None = None
        self.show_debug = False
        self.debug_lines: list[LayoutLine] = []
        self._cache: OrderedDict[tuple[int, float], QPixmap] = OrderedDict()
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent)

    def _pixmap(self, i: int) -> QPixmap:
        key = (i, round(self.zoom, 4))
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]
        dpr = self.devicePixelRatioF()
        pix = self.doc[i].get_pixmap(matrix=pymupdf.Matrix(self.zoom * dpr, self.zoom * dpr), alpha=False)
        img = QImage(pix.samples, pix.width, pix.height, pix.stride, QImage.Format.Format_RGB888).copy()
        qp = QPixmap.fromImage(img)
        qp.setDevicePixelRatio(dpr)
        self._cache[key] = qp
        while len(self._cache) > 12:
            self._cache.popitem(last=False)
        return qp

    def paintEvent(self, e) -> None:
        p = QPainter(self)
        p.fillRect(e.rect(), QColor(236, 239, 243))
        if self.doc is None:
            return
        visible = QRectF(e.rect())
        for i, r in enumerate(self.rects):
            if r.intersects(visible):
                p.drawPixmap(r.topLeft(), self._pixmap(i))
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        if self.show_debug:
            p.setPen(QPen(QColor(14, 159, 142, 90), 1))
            p.setBrush(Qt.BrushStyle.NoBrush)
            for ln in self.debug_lines:
                if visible.intersects(QRectF(ln.x0, ln.y0, ln.width, ln.height)):
                    p.drawRect(QRectF(ln.x0, ln.y0, ln.width, ln.height))
        if self.highlight is not None:
            h = self.highlight
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(HIGHLIGHT)
            p.drawRoundedRect(QRectF(h.x0 - 6, h.y0 - 3, h.width + 12, h.height + 6), 4, 4)
        if self.show_debug and self.gaze is not None:
            p.setPen(QPen(QColor(255, 255, 255), 2))
            p.setBrush(GAZE_DOT)
            p.drawEllipse(self.gaze, 9, 9)


class PdfView(QScrollArea):
    layout_changed = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.pages = PagesWidget()
        self.setWidget(self.pages)
        self.setWidgetResizable(False)
        self.setAlignment(Qt.AlignmentFlag.AlignHCenter)
        self.setFrameShape(QScrollArea.Shape.NoFrame)
        self.mode = Mode.SCROLL
        self.lines_per_page: list[list[TextLine]] = []
        self.layout_lines: list[LayoutLine] = []
        self._anim = QPropertyAnimation(self.verticalScrollBar(), b"value", self)
        self._anim.setEasingCurve(QEasingCurve.Type.InOutCubic)
        self.auto_scrolling = False
        self._anim.finished.connect(lambda: setattr(self, "auto_scrolling", False))

    # ----- document & layout -----
    def set_document(self, doc: pymupdf.Document, lines_per_page: list[list[TextLine]]) -> None:
        self.pages.doc = doc
        self.pages._cache.clear()
        self.lines_per_page = lines_per_page
        self.relayout(keep_position=False)

    def set_mode(self, mode: Mode) -> None:
        layout_mode_changed = (mode is Mode.PAGE) != (self.mode is Mode.PAGE)
        page = self.shown_page()
        self.mode = mode
        if layout_mode_changed:
            self.relayout(keep_position=False)
            self.verticalScrollBar().setValue(int(self.pages.rects[page].top() - GAP) if self.pages.rects else 0)

    def relayout(self, keep_position: bool = True) -> None:
        doc = self.pages.doc
        if doc is None:
            return
        sb = self.verticalScrollBar()
        frac = sb.value() / max(1, self.pages.height()) if keep_position else 0.0
        vw, vh = self.viewport().width(), self.viewport().height()
        sizes = [(doc[i].rect.width, doc[i].rect.height) for i in range(doc.page_count)]
        max_w = max(s[0] for s in sizes)
        max_h = max(s[1] for s in sizes)
        rects = []
        if self.mode is Mode.PAGE:
            # One page per screen: page i lives at y = i * vh, centred.
            zoom = min((vw - 2 * MARGIN) / max_w, (vh - 2 * GAP) / max_h)
            for i, (w, h) in enumerate(sizes):
                rects.append(QRectF((vw - w * zoom) / 2, i * vh + (vh - h * zoom) / 2, w * zoom, h * zoom))
            total_h = len(sizes) * vh
        else:
            zoom = min(MAX_PAGE_W, vw - 2 * MARGIN) / max_w
            y = GAP
            for w, h in sizes:
                rects.append(QRectF((vw - w * zoom) / 2, y, w * zoom, h * zoom))
                y += h * zoom + GAP
            total_h = y
        self.pages.zoom = zoom
        self.pages.rects = rects
        self.pages.setFixedSize(vw, int(total_h))
        self.layout_lines = build_layout(self.lines_per_page, [(r.left(), r.top(), 0) for r in rects], zoom)
        self.pages.debug_lines = self.layout_lines
        if keep_position:
            sb.setValue(int(frac * self.pages.height()))
        self.pages.update()
        self.layout_changed.emit()

    def resizeEvent(self, e) -> None:
        super().resizeEvent(e)
        self.relayout()

    # ----- position -----
    @property
    def scroll_y(self) -> float:
        return float(self.verticalScrollBar().value())

    def shown_page(self) -> int:
        rects = self.pages.rects
        if not rects:
            return 0
        probe = self.scroll_y + (5 if self.mode is Mode.PAGE else self.viewport().height() / 3)
        page = 0
        for i, r in enumerate(rects):
            if r.top() - GAP <= probe:
                page = i
        return page

    def _page_top(self, i: int) -> float:
        if self.mode is Mode.PAGE:
            return i * self.viewport().height()
        return self.pages.rects[i].top() - GAP

    # ----- movement -----
    def animate_to(self, y: float, ms: int = 450) -> None:
        sb = self.verticalScrollBar()
        y = max(sb.minimum(), min(sb.maximum(), int(y)))
        self._anim.stop()
        self._anim.setDuration(ms)
        self._anim.setStartValue(sb.value())
        self._anim.setEndValue(y)
        self.auto_scrolling = True
        self._anim.start()

    def smooth_scroll_by(self, dy: float) -> None:
        self.animate_to(self.scroll_y + dy, ms=500)

    def go_to_page(self, i: int) -> None:
        if self.pages.rects:
            i = max(0, min(len(self.pages.rects) - 1, i))
            self.animate_to(self._page_top(i), ms=350)

    def next_page(self) -> None:
        self.go_to_page(self.shown_page() + 1)

    def prev_page(self) -> None:
        self.go_to_page(self.shown_page() - 1)
