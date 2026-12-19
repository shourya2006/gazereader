# First-time setup: position check, 9 dots + 4 check dots, then the result.
import time

from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import QWidget

from ..calibration import CalibrationSession, checkPts, ninePts
from ..paths import CALIBRATION_SAMPLES_PATH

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

    def __init__(self, parent = None):
        super().__init__(parent)
        self.setWindowTitle('GazeReader setup')
        # frameless + on top, sized to the screen: no separate macOS Space where focus gets lost
        self.setWindowFlags(Qt.WindowType.Window | Qt.WindowType.FramelessWindowHint
                            | Qt.WindowType.WindowStaysOnTopHint)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setStyleSheet('background: white;')
        self.state = 'position'
        self.preview = None
        self.last = None
        self.session = None
        self.result = None
        self.errMsg = ''
        self.targets = []
        self.nTrain = 0
        self.idx = 0
        self.t0 = 0.0
        self.timer = QTimer(self, interval = 16, timeout = self.tick)

    def present(self, screen):
        self.setGeometry(screen.geometry())
        self.show()
        self.raise_()
        self.activateWindow()
        self.setFocus()

    def setFrame(self, img):
        self.preview = img
        if self.state == 'position':
            self.update()

    def onFeats(self, f):
        self.last = f
        if self.state != 'dots' or not f.valid:
            return
        elapsed = time.monotonic() - self.t0
        if SETTLE_S <= elapsed <= SETTLE_S + COLLECT_S + EXTRA_S:
            x, y = self.targets[self.idx]
            g = self.mapToGlobal(QPointF(x, y))
            self.session.add(self.idx, (g.x(), g.y()), f.vector, validation = self.idx >= self.nTrain)

    def begin(self):
        screen = self.screen().geometry()
        self.session = CalibrationSession(screen.width(), screen.height())
        train = ninePts(self.width(), self.height())
        self.nTrain = len(train)
        self.targets = train + checkPts(self.width(), self.height())
        self.idx = 0
        self.state = 'dots'
        self.t0 = time.monotonic()
        self.timer.start()

    def tick(self):
        elapsed = time.monotonic() - self.t0
        cnt = len(self.session.samples.get(self.idx, []))
        done = elapsed >= SETTLE_S + COLLECT_S and (cnt >= MIN_SAMPLES or elapsed >= SETTLE_S + COLLECT_S + EXTRA_S)
        if done:
            self.idx += 1
            self.t0 = time.monotonic()
            if self.idx >= len(self.targets):
                self.timer.stop()
                self.finish()
        self.update()

    def finish(self):
        try:
            self.session.saveRaw(CALIBRATION_SAMPLES_PATH)
        except OSError:
            pass

        try:
            self.result = self.session.fit()
            self.errMsg = ''
        except ValueError:
            self.result = None
            self.errMsg = 'Not enough good samples. Check the lighting and that your face is visible.'
        self.state = 'result'
        self.update()

    def advance(self):
        # Space, Return or a click: start the dots, or accept the result
        if self.state == 'position' and self.last and self.last.face:
            self.begin()
        elif self.state == 'result' and self.result is not None:
            self.finished.emit(self.result)

    def mousePressEvent(self, e):
        if self.state != 'dots':
            self.advance()

    def keyPressEvent(self, e):
        k = e.key()
        if k == Qt.Key.Key_Escape:
            self.timer.stop()
            self.cancelled.emit()
        elif k in (Qt.Key.Key_Space, Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self.advance()
        elif k == Qt.Key.Key_R and self.state == 'result':
            self.state = 'position'
            self.update()

    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        if self.state == 'position':
            self.drawPos(p)
        elif self.state == 'dots':
            self.drawDots(p)
        else:
            self.drawRes(p)

    def text(self, p, y, msg, size = 15, color = NAVY, bold = False):
        f = QFont()
        f.setPointSize(size)
        f.setBold(bold)
        p.setFont(f)
        p.setPen(color)
        p.drawText(QRectF(0, y, self.width(), size * 2.2), Qt.AlignmentFlag.AlignHCenter, msg)

    def drawPos(self, p):
        w, h = self.width(), self.height()
        self.text(p, h * 0.08, "Let's get you set up", 26, NAVY, True)
        self.text(p, h * 0.08 + 50, 'Sit the way you normally read. Video stays on this Mac and is never saved.', 14, MUTED)

        if self.preview is not None:
            img = self.preview
            box = QRectF((w - img.width()) / 2, h * 0.22, img.width(), img.height())
            p.drawImage(box, img)
            p.setPen(QPen(TEAL, 3, Qt.PenStyle.DashLine))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawEllipse(box.center(), img.width() * 0.17, img.height() * 0.36)
            y = box.bottom() + 24
        else:
            self.text(p, h * 0.4, 'Starting camera...', 16, MUTED)
            y = h * 0.5

        f = self.last
        if f is None:
            tip, color = 'Waiting for the camera...', MUTED
        elif not f.face:
            tip, color = "I can't see your face. Move into the oval.", AMBER
        elif f.brightness < 60:
            tip, color = "It's a bit dark. Try facing a window or a lamp.", AMBER
        else:
            tip, color = 'Looks good! Press Space (or click), then follow each dot with your eyes.', TEAL
        self.text(p, y, tip, 16, color, True)
        self.text(p, y + 36, 'Keep your head still during the dots. Esc to cancel.', 13, MUTED)

    def drawDots(self, p):
        if self.idx >= len(self.targets):
            return

        for i in range(len(self.targets)):
            if i != self.idx:
                x, y = self.targets[i]
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(QColor(201, 206, 214) if i > self.idx else QColor(232, 245, 243))
                p.drawEllipse(QPointF(x, y), 4, 4)

        x, y = self.targets[self.idx]
        elapsed = time.monotonic() - self.t0
        r = 22 - 14 * min(1.0, elapsed / SETTLE_S)   # shrinks to draw the eye in
        p.setPen(QPen(AMBER, 3))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawEllipse(QPointF(x, y), r + 6, r + 6)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(AMBER if elapsed >= SETTLE_S else QColor(242, 165, 65, 160))
        p.drawEllipse(QPointF(x, y), r, r)
        p.setBrush(NAVY)
        p.drawEllipse(QPointF(x, y), 2.5, 2.5)

        if self.idx < self.nTrain:
            label = f'Look at the dot  ({self.idx + 1} of {self.nTrain})'
        else:
            label = f'Accuracy check  ({self.idx - self.nTrain + 1} of {len(self.targets) - self.nTrain})'
        self.text(p, self.height() * 0.5 + 60, label, 13, MUTED)

    def drawRes(self, p):
        h = self.height()
        if self.result is None:
            self.text(p, h * 0.35, "Setup didn't work this time", 24, NAVY, True)
            self.text(p, h * 0.35 + 50, self.errMsg, 15, AMBER)
            self.text(p, h * 0.35 + 90, 'Press R to try again, or Esc to cancel.', 14, MUTED)
            return

        err = self.result.err
        if err < 90:
            verdict, color = 'Great accuracy.', TEAL
        elif err < 160:
            verdict, color = 'Good enough to read with.', TEAL
        else:
            verdict, color = 'Rough. Better light or sitting a bit closer usually helps.', AMBER
        self.text(p, h * 0.32, 'All set', 28, NAVY, True)
        self.text(p, h * 0.32 + 56, f'Accuracy check: about {err:.0f} pixels off on average. {verdict}', 16, color, True)
        self.text(p, h * 0.32 + 96, 'GazeReader follows whole lines, so it copes with a few lines of error.', 14, MUTED)
        self.text(p, h * 0.32 + 140, 'Space or click to start reading  ·  R to redo  ·  Esc to cancel', 14, NAVY)
