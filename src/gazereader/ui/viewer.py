# The PDF view: pages stacked vertically, smooth animated scrolling, line highlight.
from collections import OrderedDict

import pymupdf
from PySide6.QtCore import QEasingCurve, QPropertyAnimation, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import QScrollArea, QWidget

from ..controller import Mode
from ..pdf_layout import mkLayout

GAP = 16
MARGIN = 30
MAX_PAGE_W = 1000
HIGHLIGHT = QColor(242, 165, 65, 70)
GAZE_DOT = QColor(14, 159, 142, 200)


class PagesWidget(QWidget):
    def __init__(self, parent = None):
        super().__init__(parent)
        self.doc = None
        self.zoom = 1.0
        self.rects = []
        self.highlight = None
        self.gaze = None
        self.debug = False
        self.dbgLines = []
        self.cache = OrderedDict()
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent)

    def pm(self, i):
        key = (i, round(self.zoom, 4))
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key]

        dpr = self.devicePixelRatioF()
        pix = self.doc[i].get_pixmap(matrix = pymupdf.Matrix(self.zoom * dpr, self.zoom * dpr), alpha = False)
        img = QImage(pix.samples, pix.width, pix.height, pix.stride, QImage.Format.Format_RGB888).copy()
        qp = QPixmap.fromImage(img)
        qp.setDevicePixelRatio(dpr)
        self.cache[key] = qp
        while len(self.cache) > 12:
            self.cache.popitem(last = False)
        return self.cache[key]

    def paintEvent(self, e):
        p = QPainter(self)
        p.fillRect(e.rect(), QColor(236, 239, 243))
        if self.doc is None:
            return

        visible = QRectF(e.rect())
        for i in range(len(self.rects)):
            if self.rects[i].intersects(visible):
                p.drawPixmap(self.rects[i].topLeft(), self.pm(i))

        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        if self.debug:
            p.setPen(QPen(QColor(14, 159, 142, 90), 1))
            p.setBrush(Qt.BrushStyle.NoBrush)
            for ln in self.dbgLines:
                box = QRectF(ln.x0, ln.y0, ln.width, ln.height)
                if visible.intersects(box):
                    p.drawRect(box)

        if self.highlight is not None:
            h = self.highlight
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(HIGHLIGHT)
            p.drawRoundedRect(QRectF(h.x0 - 6, h.y0 - 3, h.width + 12, h.height + 6), 4, 4)

        if self.debug and self.gaze is not None:
            p.setPen(QPen(QColor(255, 255, 255), 2))
            p.setBrush(GAZE_DOT)
            p.drawEllipse(self.gaze, 9, 9)


class Ring(QWidget):
    # progress ring in a corner while you hold your gaze there (next / previous page)
    def __init__(self, parent = None):
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.zone = None
        self.frac = 0.0

    def set(self, zone, frac):
        if zone != self.zone or abs(frac - self.frac) > 0.02:
            self.zone, self.frac = zone, frac
            self.update()

    def paintEvent(self, e):
        if self.zone is None or self.frac <= 0:
            return
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        cx = self.width() - 46
        cy = self.height() - 46 if self.zone == 'next' else 46
        box = QRectF(cx - 26, cy - 26, 52, 52)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(31, 42, 68, 200))
        p.drawEllipse(box)
        p.setPen(QPen(QColor(242, 165, 65), 5))
        p.drawArc(box.adjusted(4, 4, -4, -4), 90 * 16, -int(360 * 16 * self.frac))
        f = QFont()
        f.setPointSize(16)
        f.setBold(True)
        p.setFont(f)
        p.setPen(QColor(255, 255, 255))
        p.drawText(box, Qt.AlignmentFlag.AlignCenter, '↓' if self.zone == 'next' else '↑')


class PdfView(QScrollArea):
    relaid = Signal()

    def __init__(self, parent = None):
        super().__init__(parent)
        self.pages = PagesWidget()
        self.setWidget(self.pages)
        self.setWidgetResizable(False)
        self.setAlignment(Qt.AlignmentFlag.AlignHCenter)
        self.setFrameShape(QScrollArea.Shape.NoFrame)
        self.mode = Mode.SCROLL
        self.perPage = []
        self.lines = []
        self.auto = False
        self.anim = QPropertyAnimation(self.verticalScrollBar(), b'value', self)
        self.anim.setEasingCurve(QEasingCurve.Type.InOutCubic)
        self.anim.finished.connect(lambda: setattr(self, 'auto', False))
        self.ring = Ring(self.viewport())

    def setDoc(self, doc, perPage):
        self.pages.doc = doc
        self.pages.cache.clear()
        self.perPage = perPage
        self.relayout(keep = False)

    def setMode(self, mode):
        changes = (mode is Mode.PAGE) != (self.mode is Mode.PAGE)
        page = self.shown()
        self.mode = mode
        if changes:
            self.relayout(keep = False)
            self.verticalScrollBar().setValue(int(self.pages.rects[page].top() - GAP) if self.pages.rects else 0)

    def relayout(self, keep = True):
        doc = self.pages.doc
        if doc is None:
            return

        sb = self.verticalScrollBar()
        frac = sb.value() / max(1, self.pages.height()) if keep else 0.0
        vw, vh = self.viewport().width(), self.viewport().height()
        sizes = [(doc[i].rect.width, doc[i].rect.height) for i in range(doc.page_count)]
        maxW = max(w for w, _ in sizes)
        maxH = max(h for _, h in sizes)

        rects = []
        if self.mode is Mode.PAGE:
            # one page per screen: page i lives at y = i * vh, centred
            zoom = min((vw - 2 * MARGIN) / maxW, (vh - 2 * GAP) / maxH)
            for i in range(len(sizes)):
                w, h = sizes[i]
                rects.append(QRectF((vw - w * zoom) / 2, i * vh + (vh - h * zoom) / 2, w * zoom, h * zoom))
            totalH = len(sizes) * vh
        else:
            zoom = min(MAX_PAGE_W, vw - 2 * MARGIN) / maxW
            y = GAP
            for w, h in sizes:
                rects.append(QRectF((vw - w * zoom) / 2, y, w * zoom, h * zoom))
                y += h * zoom + GAP
            totalH = y

        self.pages.zoom = zoom
        self.pages.rects = rects
        self.pages.setFixedSize(vw, int(totalH))
        self.lines = mkLayout(self.perPage, [(r.left(), r.top()) for r in rects], zoom)
        self.pages.dbgLines = self.lines
        if keep:
            sb.setValue(int(frac * self.pages.height()))
        self.pages.update()
        self.relaid.emit()

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self.ring.setGeometry(self.viewport().rect())
        self.relayout()

    @property
    def sy(self):
        return float(self.verticalScrollBar().value())

    def shown(self):
        rects = self.pages.rects
        if not rects:
            return 0
        probe = self.sy + (5 if self.mode is Mode.PAGE else self.viewport().height() / 3)
        page = 0
        for i in range(len(rects)):
            if rects[i].top() - GAP <= probe:
                page = i
        return page

    def top(self, i):
        return i * self.viewport().height() if self.mode is Mode.PAGE else self.pages.rects[i].top() - GAP

    def goTo(self, y, ms = 300):
        sb = self.verticalScrollBar()
        y = max(sb.minimum(), min(sb.maximum(), int(y)))
        self.anim.stop()
        self.anim.setDuration(ms)
        self.anim.setStartValue(sb.value())
        self.anim.setEndValue(y)
        self.auto = True
        self.anim.start()

    def room(self, dy):
        # how far the page can actually move by dy (0 at the top/bottom)
        sb = self.verticalScrollBar()
        y = max(sb.minimum(), min(sb.maximum(), int(self.sy + dy)))
        return y - self.sy

    def scrollBy(self, dy):
        self.goTo(self.sy + dy, ms = 280)

    def goPage(self, i):
        if self.pages.rects:
            i = max(0, min(len(self.pages.rects) - 1, i))
            self.goTo(self.top(i), ms = 250)

    def nextPg(self):
        self.goPage(self.shown() + 1)

    def prevPg(self):
        self.goPage(self.shown() - 1)
