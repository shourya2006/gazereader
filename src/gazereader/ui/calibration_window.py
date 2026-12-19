"""First-time setup: position check, then follow 9 dots, then show the result."""
from __future__ import annotations

import time

from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPen
from PySide6.QtWidgets import QWidget

from ..calibration import CalibrationSession, GazeCalibration, nine_point_targets
from ..features import FaceFeatures

TEAL = QColor(14, 159, 142)
NAVY = QColor(31, 42, 68)
AMBER = QColor(242, 165, 65)
MUTED = QColor(107, 114, 128)

SETTLE_S = 0.8      # let the eyes land on the dot before recording
COLLECT_S = 1.2
EXTRA_S = 1.5       # extra time if too few good samples (blinks, lost face)
MIN_SAMPLES = 10


class CalibrationWindow(QWidget):
    finished = Signal(object)   # GazeCalibration
    cancelled = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("GazeReader setup")
        self.setWindowFlag(Qt.WindowType.FramelessWindowHint)
        self.setStyleSheet("background: white;")
        self.state = "position"
        self.preview: QImage | None = None
        self.last: FaceFeatures | None = None
        self.session: CalibrationSession | None = None
        self.result: GazeCalibration | None = None
        self.error_text = ""
        self.targets: list[tuple[float, float]] = []
        self.idx = 0
        self.dot_t0 = 0.0
        self._timer = QTimer(self, interval=16, timeout=self._tick)

    # ----- inputs -----
    def set_preview(self, img: QImage) -> None:
        self.preview = img
        if self.state == "position":
            self.update()

    def on_features(self, f: FaceFeatures) -> None:
        self.last = f
        if self.state != "dots" or not f.gaze_valid:
            return
        elapsed = time.monotonic() - self.dot_t0
        if SETTLE_S <= elapsed <= SETTLE_S + COLLECT_S + EXTRA_S:
            x, y = self.targets[self.idx]
            g = self.mapToGlobal(QPointF(x, y))
            self.session.add(self.idx, (g.x(), g.y()), f.vector)

    # ----- flow -----
    def start_dots(self) -> None:
        screen = self.screen().geometry()
        self.session = CalibrationSession(screen.width(), screen.height())
        self.targets = nine_point_targets(self.width(), self.height())
        self.idx, self.state = 0, "dots"
        self.dot_t0 = time.monotonic()
        self._timer.start()

    def _tick(self) -> None:
        elapsed = time.monotonic() - self.dot_t0
        n = len(self.session.samples.get(self.idx, []))
        done = elapsed >= SETTLE_S + COLLECT_S and (n >= MIN_SAMPLES or elapsed >= SETTLE_S + COLLECT_S + EXTRA_S)
        if done:
            self.idx += 1
            self.dot_t0 = time.monotonic()
            if self.idx >= len(self.targets):
                self._timer.stop()
                self._finish()
        self.update()

    def _finish(self) -> None:
        try:
            self.result = self.session.fit()
            self.error_text = ""
        except ValueError:
            self.result = None
            self.error_text = "Not enough good samples. Check the lighting and that your face is visible."
        self.state = "result"
        self.update()

    def keyPressEvent(self, e) -> None:
        k = e.key()
        if k == Qt.Key.Key_Escape:
            self._timer.stop()
            self.cancelled.emit()
        elif k == Qt.Key.Key_Space:
            if self.state == "position" and self.last and self.last.face_present:
                self.start_dots()
            elif self.state == "result" and self.result is not None:
                self.finished.emit(self.result)
        elif k == Qt.Key.Key_R and self.state == "result":
            self.state = "position"
            self.update()

    # ----- drawing -----
    def paintEvent(self, _e) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        getattr(self, f"_paint_{self.state}")(p)

    def _text(self, p: QPainter, y: float, text: str, size: int = 15, color: QColor = NAVY, bold=False):
        f = QFont()
        f.setPointSize(size)
        f.setBold(bold)
        p.setFont(f)
        p.setPen(color)
        p.drawText(QRectF(0, y, self.width(), size * 2.2), Qt.AlignmentFlag.AlignHCenter, text)

    def _paint_position(self, p: QPainter) -> None:
        w, h = self.width(), self.height()
        self._text(p, h * 0.08, "Let's get you set up", 26, NAVY, True)
        self._text(p, h * 0.08 + 50, "Sit the way you normally read. Video stays on this Mac and is never saved.", 14, MUTED)
        if self.preview is not None:
            img = self.preview
            target = QRectF((w - img.width()) / 2, h * 0.22, img.width(), img.height())
            p.drawImage(target, img)
            p.setPen(QPen(TEAL, 3, Qt.PenStyle.DashLine))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawEllipse(target.center(), img.width() * 0.17, img.height() * 0.36)
            y = target.bottom() + 24
        else:
            self._text(p, h * 0.4, "Starting camera...", 16, MUTED)
            y = h * 0.5
        f = self.last
        if f is None:
            tip, color = "Waiting for the camera...", MUTED
        elif not f.face_present:
            tip, color = "I can't see your face. Move into the oval.", AMBER
        elif f.brightness < 60:
            tip, color = "It's a bit dark. Try facing a window or a lamp.", AMBER
        else:
            tip, color = "Looks good! Press Space, then follow each dot with your eyes.", TEAL
        self._text(p, y, tip, 16, color, True)
        self._text(p, y + 36, "Keep your head still during the dots. Esc to cancel.", 13, MUTED)

    def _paint_dots(self, p: QPainter) -> None:
        if self.idx >= len(self.targets):
            return
        for i, (x, y) in enumerate(self.targets):
            if i != self.idx:
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(QColor(201, 206, 214) if i > self.idx else QColor(232, 245, 243))
                p.drawEllipse(QPointF(x, y), 4, 4)
        x, y = self.targets[self.idx]
        elapsed = time.monotonic() - self.dot_t0
        r = 22 - 14 * min(1.0, elapsed / SETTLE_S)            # shrinks to draw the eye in
        p.setPen(QPen(AMBER, 3))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawEllipse(QPointF(x, y), r + 6, r + 6)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(AMBER if elapsed >= SETTLE_S else QColor(242, 165, 65, 160))
        p.drawEllipse(QPointF(x, y), r, r)
        p.setBrush(NAVY)
        p.drawEllipse(QPointF(x, y), 2.5, 2.5)
        self._text(p, self.height() * 0.5 + 60, f"Look at the dot  ({self.idx + 1} of {len(self.targets)})", 13, MUTED)

    def _paint_result(self, p: QPainter) -> None:
        h = self.height()
        if self.result is None:
            self._text(p, h * 0.35, "Setup didn't work this time", 24, NAVY, True)
            self._text(p, h * 0.35 + 50, self.error_text, 15, AMBER)
            self._text(p, h * 0.35 + 90, "Press R to try again, or Esc to cancel.", 14, MUTED)
            return
        err = self.result.loo_error_px
        if err < 90:
            verdict, color = "Great accuracy.", TEAL
        elif err < 160:
            verdict, color = "Good enough to read with.", TEAL
        else:
            verdict, color = "Rough. Better light or sitting a bit closer usually helps.", AMBER
        self._text(p, h * 0.32, "All set", 28, NAVY, True)
        self._text(p, h * 0.32 + 56, f"Average error: about {err:.0f} pixels. {verdict}", 16, color, True)
        self._text(p, h * 0.32 + 96,
                   "GazeReader follows whole lines, so it copes with a few lines of error.", 14, MUTED)
        self._text(p, h * 0.32 + 140, "Space to start reading  ·  R to redo  ·  Esc to cancel", 14, NAVY)
