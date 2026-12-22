# Main reading window: gaze -> tracker -> controller -> viewer.
import math
import sys
import time
import traceback
from pathlib import Path

import pymupdf
from PySide6.QtCore import QPoint, QPointF, QSettings, Qt, QTimer
from PySide6.QtGui import QAction, QActionGroup, QCursor, QKeySequence, QShortcut
from PySide6.QtWidgets import QFileDialog, QLabel, QMainWindow, QMessageBox, QSizePolicy, QToolBar, QWidget

from ..calibration import GazeCalibration
from ..controller import Controller, Dwell, Frame, Mode, Status
from ..filters import PointFilter
from ..paths import CALIBRATION_PATH, SESSIONS_DIR
from ..pdf_layout import getLines
from ..recorder import Recorder
from ..tracker import ReadingTracker
from .calibration_window import CalibrationWindow
from .viewer import PdfView

STATUS_STYLE = {
    Status.FOLLOWING: ('#0e9f8e', '#e8f5f3'),
    Status.WAITING: ('#b7791f', '#fff6e8'),
    Status.PAUSED: ('#6b7280', '#eef0f3'),
    Status.NO_FACE: ('#c53030', '#fdecec'),
    Status.NOT_SET_UP: ('#c53030', '#fdecec'),
}
SCROLL_SETTLE_S = 0.35
PAGE_SETTLE_S = 0.4


class MainWindow(QMainWindow):
    def __init__(self, source = 'camera', worker = None, record = False, recal = False):
        super().__init__()
        self.setWindowTitle('GazeReader')
        self.resize(1200, 900)
        self.source = source   # 'camera' | 'mouse'
        self.worker = worker
        self.cal = None if recal else GazeCalibration.load(CALIBRATION_PATH)
        self.calWin = None
        self.filter = PointFilter()
        self.tracker = ReadingTracker()
        self.ctrl = Controller()
        self.dwell = Dwell()
        self.mode = Mode.SCROLL
        self.hl = True
        self.docPath = None
        self.recorder = Recorder(SESSIONS_DIR) if record else None
        self.undoY = None
        self.st = None
        self.blockT = 0.0   # swallow keys right after setup closes
        self.errT = -1e9
        self.closing = False

        self.view = PdfView()
        self.setCentralWidget(self.view)
        self.view.relaid.connect(self.onRelaid)
        self.view.verticalScrollBar().valueChanged.connect(self.onScroll)
        self.mkBar()
        self.mkKeys()

        self.toast = QLabel(self)
        self.toast.setStyleSheet('background: rgba(31,42,68,0.92); color: white; padding: 8px 16px;'
                                 'border-radius: 10px; font-size: 13px;')
        self.toast.hide()
        self.toastT = QTimer(self, singleShot = True, timeout = self.toast.hide)

        if source == 'camera' and worker is not None:
            worker.featsReady.connect(self.onFeats)
            worker.failed.connect(self.camFail)
            worker.start()
            if self.cal is None:
                QTimer.singleShot(400, self.calibrate)
        else:
            self.mouseT = QTimer(self, interval = 33, timeout = self.onMouse)
            self.mouseT.start()
            QTimer.singleShot(500, lambda: self.say('Mouse demo: the pointer stands in for your eyes'))

    def mkBar(self):
        tb = QToolBar('Main', self)
        tb.setMovable(False)
        self.addToolBar(tb)
        tb.addAction(QAction('Open…', self, triggered = self.openDlg))
        tb.addSeparator()

        group = QActionGroup(self)
        group.setExclusive(True)
        self.modeActs = {}
        for mode, label in ((Mode.SCROLL, 'Scroll'), (Mode.PAGE, 'Page'), (Mode.PAUSED, 'Paused')):
            a = QAction(label, self, checkable = True)
            a.triggered.connect(lambda _ = False, m = mode: self.setMode(m))
            group.addAction(a)
            tb.addAction(a)
            self.modeActs[mode] = a
        self.modeActs[Mode.SCROLL].setChecked(True)
        tb.addSeparator()

        if self.source == 'camera':
            tb.addAction(QAction('Calibrate', self, triggered = self.calibrate))
        self.hlAct = QAction('Highlight line', self, checkable = True, checked = True,
                                       triggered = self.toggleHl)
        tb.addAction(self.hlAct)
        self.dbgAct = QAction('Debug', self, checkable = True, triggered = self.toggleDbg)
        tb.addAction(self.dbgAct)

        spacer = QWidget()
        spacer.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        tb.addWidget(spacer)
        self.stLbl = QLabel()
        tb.addWidget(self.stLbl)
        self.setSt(Status.WAITING)

    def mkKeys(self):
        def sc(keys, fn):
            QShortcut(QKeySequence(keys), self, activated = fn)

        sc(Qt.Key.Key_Space, self.pause)
        sc(Qt.Key.Key_D, lambda: self.dbgAct.trigger())
        sc(Qt.Key.Key_H, lambda: self.hlAct.trigger())
        sc(Qt.Key.Key_U, self.undo)
        sc(Qt.Key.Key_Right, self.goNext)
        sc(Qt.Key.Key_PageDown, self.goNext)
        sc(Qt.Key.Key_Left, self.goPrev)
        sc(Qt.Key.Key_PageUp, self.goPrev)
        sc(QKeySequence.StandardKey.Open, self.openDlg)
        if self.source == 'camera':
            sc(Qt.Key.Key_C, self.calibrate)

    def openDlg(self):
        path, _ = QFileDialog.getOpenFileName(self, 'Open PDF', str(Path.home()), 'PDF files (*.pdf)')
        if path:
            self.openPdf(Path(path))

    def openPdf(self, path):
        self.savePos()
        doc = pymupdf.open(path)
        self.docPath = path
        if self.recorder:
            self.recorder.doc(path)
        self.setWindowTitle(f'GazeReader · {path.name}')
        self.tracker.reset()
        self.view.setDoc(doc, getLines(doc))
        if not self.view.lines:
            self.say('This PDF has no selectable text (scanned?). Following needs real text.', 5000)
        frac = QSettings().value(f'position/{path}', 0.0, type = float)
        QTimer.singleShot(0, lambda: self.view.verticalScrollBar().setValue(int(frac * self.view.pages.height())))

    def savePos(self):
        if self.docPath and self.view.pages.height() > 0:
            QSettings().setValue(f'position/{self.docPath}', self.view.sy / self.view.pages.height())

    def setMode(self, mode):
        self.mode = mode
        self.modeActs[mode].setChecked(True)
        self.view.setMode(mode)
        if self.worker is not None and mode is Mode.PAUSED:
            self.say('Paused: your eyes are ignored. Space to resume.')

    def pause(self):
        # the Space that closes setup must not also pause the reader
        if time.monotonic() < self.blockT:
            return
        self.setMode(Mode.PAUSED if self.mode is not Mode.PAUSED else Mode.SCROLL)

    def toggleHl(self, on):
        self.hl = on

    def toggleDbg(self, on):
        self.view.pages.debug = on
        self.view.pages.update()

    def say(self, msg, ms = 2200):
        self.toast.setText(msg)
        self.toast.adjustSize()
        self.toast.move((self.width() - self.toast.width()) // 2, self.height() - self.toast.height() - 40)
        self.toast.raise_()
        self.toast.show()
        self.toastT.start(ms)

    def setSt(self, s):
        if s is self.st:
            return
        self.st = s
        fg, bg = STATUS_STYLE[s]
        self.stLbl.setText(f'● {s.value}')
        self.stLbl.setStyleSheet(f'color: {fg}; background: {bg}; border-radius: 11px;'
                                       'padding: 3px 12px; font-weight: 600;')

    def goNext(self):
        self.view.nextPg()
        self.ctrl.manual(time.monotonic())

    def goPrev(self):
        self.view.prevPg()
        self.ctrl.manual(time.monotonic())

    def undo(self):
        if self.undoY is None:
            return
        self.view.goTo(self.undoY)
        self.tracker.suppress(time.monotonic() + SCROLL_SETTLE_S)
        self.ctrl.manual(time.monotonic() + 1.5)
        self.undoY = None
        self.say('Undone')

    def turn(self, t, step):
        pg = max(0, min(self.view.shown() + step, len(self.view.pages.rects) - 1))
        if pg == self.view.shown():
            return
        self.undoY = self.view.sy
        self.view.goPage(pg)
        first = next((l.id for l in self.view.lines if l.page == pg), None)
        if first is not None:
            self.tracker.jumpTo(first)   # carry on reading from the top of that page
        self.tracker.suppress(t + PAGE_SETTLE_S)
        self.ctrl.manual(t)
        self.say('Next page' if step > 0 else 'Previous page')

    def onScroll(self, value):
        if not self.view.auto:
            self.ctrl.manual(time.monotonic())

    def onRelaid(self):
        self.tracker.setLines(self.view.lines)
        if self.recorder:
            vp = self.view.viewport()
            pages = [[r.x(), r.y(), r.width(), r.height()] for r in self.view.pages.rects]
            self.recorder.layout(self.view.lines, vp.height(), vp.width(), self.view.pages.zoom, pages)

    def calibrate(self):
        if self.worker is None or self.calWin is not None:
            return
        self.calWin = CalibrationWindow()
        self.calWin.finished.connect(self.calDone)
        self.calWin.cancelled.connect(self.calCancel)
        self.worker.frameReady.connect(self.calWin.setFrame)
        self.worker.showFrame = True
        self.calWin.present(self.screen())

    def calDone(self, cal):
        cal.save(CALIBRATION_PATH)
        self.cal = cal
        self.filter.reset()
        self.tracker.reset()
        self.calClosed()
        self.say(f'Calibrated · accuracy check about {cal.err:.0f} px')

    def calCancel(self):
        self.calClosed()
        if self.cal is None:
            self.say('Setup cancelled · press C to set up and start following', 4000)

    def calClosed(self):
        if self.worker is not None:
            self.worker.showFrame = False
            try:
                self.worker.frameReady.disconnect(self.calWin.setFrame)
            except (RuntimeError, TypeError):
                pass
        if self.calWin is not None:
            self.calWin.close()
            self.calWin.deleteLater()
            self.calWin = None
        self.blockT = time.monotonic() + 1.0
        if self.mode is Mode.PAUSED:
            self.setMode(Mode.SCROLL)
        self.raise_()
        self.activateWindow()

    def camFail(self, msg):
        QMessageBox.warning(self, 'Camera unavailable', msg)

    def onFeats(self, f):
        if self.closing:   # frames still queued while the window shuts
            return
        if self.calWin is not None:
            self.calWin.onFeats(f)
            return
        if self.cal is None:
            self.setSt(Status.NOT_SET_UP)
            return

        try:
            sp = None
            if f.valid:
                x, y = self.cal.predict(f.vector)
                if math.isfinite(x) and math.isfinite(y):
                    # keep wild predictions bounded (they just mean "looking off screen")
                    w, h = self.cal.sw, self.cal.sh
                    x = min(max(x, -0.5 * w), 1.5 * w)
                    y = min(max(y, -0.5 * h), 1.5 * h)
                    sp = self.filter(f.t, x, y)
            self.process(f.t, f.face, sp, f)
        except Exception:
            # never freeze silently: report (at most every 5 s) and keep going
            if f.t - self.errT > 5:
                self.errT = f.t
                traceback.print_exc(file = sys.stderr)

    def onMouse(self):
        pos = QCursor.pos()
        self.process(time.monotonic(), True, (float(pos.x()), float(pos.y())))

    def process(self, t, face, sp, features = None):
        vp = self.view.viewport()
        lp = None
        local = None
        if sp is not None:
            local = vp.mapFromGlobal(QPoint(int(sp[0]), int(sp[1])))
            if vp.rect().adjusted(-60, -60, 60, 60).contains(local):   # looking at the page area
                lp = (local.x() + self.view.horizontalScrollBar().value(), local.y() + self.view.sy)

        out = self.tracker.update(t, lp)
        lines = self.view.lines
        ln = lines[out.lineId] if out.lineId is not None and out.lineId < len(lines) else None
        nxt = lines[ln.id + 1] if ln is not None and ln.id + 1 < len(lines) else None
        frame = Frame(t, face, out,
                      ln.cy - self.view.sy if ln else None,
                      ln.page if ln else None,
                      bool(ln and ln.last),
                      self.view.shown(), vp.height(), self.mode,
                      nxt.cy - self.view.sy if nxt else None)
        status, actions = self.ctrl.update(frame)

        for a in actions:
            if a.kind == 'scrollBy':
                dy = self.view.room(a.amt)
                if abs(dy) < 8:   # already at the top/bottom of the doc: nothing to move
                    continue
                self.undoY = self.view.sy
                self.view.scrollBy(dy)
                self.tracker.suppress(t + SCROLL_SETTLE_S)
            elif a.kind == 'nextPg':
                self.undoY = self.view.sy
                self.view.nextPg()
                self.tracker.suppress(t + PAGE_SETTLE_S)
                self.say('Page turned · press U to undo')

        # corner glances: hold bottom-right for the next page, top-right for the previous
        zone, frac, fired = None, 0.0, None
        if self.mode is not Mode.PAUSED and face and not actions:
            pt = (local.x(), local.y()) if local is not None else None
            zone, frac, fired = self.dwell.update(t, pt, vp.width(), vp.height())
        self.view.ring.set(zone, frac)
        if fired:
            self.turn(t, 1 if fired == 'next' else -1)

        self.setSt(status)
        pages = self.view.pages
        pages.highlight = ln if self.hl and self.mode is not Mode.PAUSED else None
        if pages.debug:
            pages.gaze = QPointF(*lp) if lp else None
        pages.update()

        if self.recorder:
            feat = features.vector.tolist() if features is not None and features.vector is not None else None
            self.recorder.sample(t = t, face = face, mode = self.mode.value, scroll = self.view.sy,
                                 shown = frame.shown, feat = feat,
                                 screen = list(sp) if sp else None,
                                 layout = list(lp) if lp else None,
                                 line = out.lineId, status = status.value,
                                 actions = [a.kind for a in actions] + (['turn' + fired.capitalize()] if fired else []))

    def closeEvent(self, e):
        self.closing = True
        self.savePos()
        if self.worker is not None:
            # stop listening first: frames already queued must not reach a closed recording
            try:
                self.worker.featsReady.disconnect(self.onFeats)
            except (RuntimeError, TypeError):
                pass
            self.worker.stop()
        if self.recorder:
            self.recorder.close()
            self.recorder = None
        if self.calWin is not None:
            self.calWin.close()
        super().closeEvent(e)
