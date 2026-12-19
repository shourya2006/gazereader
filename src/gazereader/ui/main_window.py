"""Main reading window: wires gaze -> tracker -> controller -> viewer."""
from __future__ import annotations

import time
from pathlib import Path

import pymupdf
from PySide6.QtCore import QPoint, QPointF, QSettings, Qt, QTimer
from PySide6.QtGui import QAction, QActionGroup, QCursor, QKeySequence, QShortcut
from PySide6.QtWidgets import (QFileDialog, QLabel, QMainWindow, QMessageBox, QSizePolicy,
                               QToolBar, QWidget)

from ..calibration import GazeCalibration
from ..controller import Controller, Frame, Mode, Status
from ..features import FaceFeatures
from ..filters import PointFilter
from ..paths import CALIBRATION_PATH, SESSIONS_DIR
from ..pdf_layout import extract_lines
from ..recorder import Recorder
from ..tracker import ReadingTracker
from .calibration_window import CalibrationWindow
from .viewer import PdfView

STATUS_STYLE = {
    Status.FOLLOWING: ("#0e9f8e", "#e8f5f3"),
    Status.WAITING: ("#b7791f", "#fff6e8"),
    Status.PAUSED: ("#6b7280", "#eef0f3"),
    Status.NO_FACE: ("#c53030", "#fdecec"),
}
SCROLL_SETTLE_S = 0.6
PAGE_SETTLE_S = 0.7


class MainWindow(QMainWindow):
    def __init__(self, source: str = "camera", camera_worker=None, record: bool = False,
                 force_calibration: bool = False):
        super().__init__()
        self.setWindowTitle("GazeReader")
        self.resize(1200, 900)
        self.source = source                     # "camera" | "mouse"
        self.worker = camera_worker
        self.calibration = None if force_calibration else GazeCalibration.load(CALIBRATION_PATH)
        self.calib_window: CalibrationWindow | None = None
        self.filter = PointFilter()
        self.tracker = ReadingTracker()
        self.controller = Controller()
        self.mode = Mode.SCROLL
        self.highlight_on = True
        self.doc_path: Path | None = None
        self.recorder = Recorder(SESSIONS_DIR) if record else None
        self._undo_y: float | None = None
        self._last_status: Status | None = None

        self.view = PdfView()
        self.setCentralWidget(self.view)
        self.view.layout_changed.connect(self._on_layout_changed)
        self.view.verticalScrollBar().valueChanged.connect(self._on_user_scroll)
        self._build_toolbar()
        self._build_shortcuts()
        self.toast = QLabel(self)
        self.toast.setStyleSheet("background: rgba(31,42,68,0.92); color: white; padding: 8px 16px;"
                                 "border-radius: 10px; font-size: 13px;")
        self.toast.hide()
        self._toast_timer = QTimer(self, singleShot=True, timeout=self.toast.hide)

        if source == "camera" and camera_worker is not None:
            camera_worker.features_ready.connect(self.on_features)
            camera_worker.failed.connect(self._on_camera_failed)
            camera_worker.start()
            if self.calibration is None:
                QTimer.singleShot(400, self.start_calibration)
        else:
            self._mouse_timer = QTimer(self, interval=33, timeout=self._on_mouse_tick)
            self._mouse_timer.start()
            QTimer.singleShot(500, lambda: self.show_toast("Mouse demo: the pointer stands in for your eyes"))

    # ----- UI construction -----
    def _build_toolbar(self) -> None:
        tb = QToolBar("Main", self)
        tb.setMovable(False)
        self.addToolBar(tb)
        tb.addAction(QAction("Open…", self, triggered=self.open_dialog))
        tb.addSeparator()
        group = QActionGroup(self)
        group.setExclusive(True)
        self.mode_actions = {}
        for mode, label in ((Mode.SCROLL, "Scroll"), (Mode.PAGE, "Page"), (Mode.PAUSED, "Paused")):
            a = QAction(label, self, checkable=True)
            a.triggered.connect(lambda _=False, m=mode: self.set_mode(m))
            group.addAction(a)
            tb.addAction(a)
            self.mode_actions[mode] = a
        self.mode_actions[Mode.SCROLL].setChecked(True)
        tb.addSeparator()
        if self.source == "camera":
            tb.addAction(QAction("Calibrate", self, triggered=self.start_calibration))
        self.highlight_action = QAction("Highlight line", self, checkable=True, checked=True,
                                        triggered=self._toggle_highlight)
        tb.addAction(self.highlight_action)
        self.debug_action = QAction("Debug", self, checkable=True, triggered=self._toggle_debug)
        tb.addAction(self.debug_action)
        spacer = QWidget()
        spacer.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        tb.addWidget(spacer)
        self.status_label = QLabel()
        tb.addWidget(self.status_label)
        self._set_status(Status.WAITING)

    def _build_shortcuts(self) -> None:
        def sc(keys, fn):
            QShortcut(QKeySequence(keys), self, activated=fn)
        sc(Qt.Key.Key_Space, lambda: self.set_mode(Mode.PAUSED if self.mode is not Mode.PAUSED else Mode.SCROLL))
        sc(Qt.Key.Key_D, lambda: self.debug_action.trigger())
        sc(Qt.Key.Key_H, lambda: self.highlight_action.trigger())
        sc(Qt.Key.Key_U, self.undo)
        sc(Qt.Key.Key_Right, self._manual_next)
        sc(Qt.Key.Key_PageDown, self._manual_next)
        sc(Qt.Key.Key_Left, self._manual_prev)
        sc(Qt.Key.Key_PageUp, self._manual_prev)
        sc(QKeySequence.StandardKey.Open, self.open_dialog)
        if self.source == "camera":
            sc(Qt.Key.Key_C, self.start_calibration)

    # ----- documents -----
    def open_dialog(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Open PDF", str(Path.home()), "PDF files (*.pdf)")
        if path:
            self.open_pdf(Path(path))

    def open_pdf(self, path: Path) -> None:
        self._save_position()
        doc = pymupdf.open(path)
        self.doc_path = path
        self.setWindowTitle(f"GazeReader · {path.name}")
        self.tracker.reset()
        self.view.set_document(doc, extract_lines(doc))
        if not self.view.layout_lines:
            self.show_toast("This PDF has no selectable text (scanned?). Following needs real text.", 5000)
        frac = QSettings().value(f"position/{path}", 0.0, type=float)
        QTimer.singleShot(0, lambda: self.view.verticalScrollBar().setValue(int(frac * self.view.pages.height())))

    def _save_position(self) -> None:
        if self.doc_path and self.view.pages.height() > 0:
            QSettings().setValue(f"position/{self.doc_path}", self.view.scroll_y / self.view.pages.height())

    # ----- modes & toggles -----
    def set_mode(self, mode: Mode) -> None:
        self.mode = mode
        self.mode_actions[mode].setChecked(True)
        self.view.set_mode(mode)
        if self.worker is not None and mode is Mode.PAUSED:
            self.show_toast("Paused: your eyes are ignored. Space to resume.")

    def _toggle_highlight(self, on: bool) -> None:
        self.highlight_on = on

    def _toggle_debug(self, on: bool) -> None:
        self.view.pages.show_debug = on
        self.view.pages.update()

    def show_toast(self, text: str, ms: int = 2200) -> None:
        self.toast.setText(text)
        self.toast.adjustSize()
        self.toast.move((self.width() - self.toast.width()) // 2, self.height() - self.toast.height() - 40)
        self.toast.raise_()
        self.toast.show()
        self._toast_timer.start(ms)

    def _set_status(self, s: Status) -> None:
        if s is self._last_status:
            return
        self._last_status = s
        fg, bg = STATUS_STYLE[s]
        self.status_label.setText(f"● {s.value}")
        self.status_label.setStyleSheet(f"color: {fg}; background: {bg}; border-radius: 11px;"
                                        "padding: 3px 12px; font-weight: 600;")

    # ----- manual navigation -----
    def _manual_next(self) -> None:
        self.view.next_page()
        self.controller.notify_manual_action(time.monotonic())

    def _manual_prev(self) -> None:
        self.view.prev_page()
        self.controller.notify_manual_action(time.monotonic())

    def undo(self) -> None:
        if self._undo_y is not None:
            self.view.animate_to(self._undo_y)
            self.tracker.suppress(time.monotonic() + SCROLL_SETTLE_S)
            self.controller.notify_manual_action(time.monotonic() + 1.5)
            self._undo_y = None
            self.show_toast("Undone")

    def _on_user_scroll(self, _value: int) -> None:
        if not self.view.auto_scrolling:
            self.controller.notify_manual_action(time.monotonic())

    def _on_layout_changed(self) -> None:
        self.tracker.set_lines(self.view.layout_lines)
        if self.recorder:
            self.recorder.layout(self.view.layout_lines, self.view.viewport().height())

    # ----- calibration -----
    def start_calibration(self) -> None:
        if self.worker is None or self.calib_window is not None:
            return
        self.calib_window = CalibrationWindow()
        self.calib_window.finished.connect(self._calibration_done)
        self.calib_window.cancelled.connect(self._calibration_closed)
        self.worker.preview_ready.connect(self.calib_window.set_preview)
        self.worker.preview_enabled = True
        self.calib_window.showFullScreen()
        self.calib_window.activateWindow()

    def _calibration_done(self, cal: GazeCalibration) -> None:
        cal.save(CALIBRATION_PATH)
        self.calibration = cal
        self.filter.reset()
        self.tracker.reset()
        self._calibration_closed()
        self.show_toast(f"Calibrated · average error about {cal.loo_error_px:.0f} px")

    def _calibration_closed(self) -> None:
        if self.worker is not None:
            self.worker.preview_enabled = False
            try:
                self.worker.preview_ready.disconnect(self.calib_window.set_preview)
            except (RuntimeError, TypeError):
                pass
        if self.calib_window is not None:
            self.calib_window.close()
            self.calib_window.deleteLater()
            self.calib_window = None
        self.raise_()
        self.activateWindow()

    def _on_camera_failed(self, message: str) -> None:
        QMessageBox.warning(self, "Camera unavailable", message)

    # ----- the gaze pipeline -----
    def on_features(self, f: FaceFeatures) -> None:
        if self.calib_window is not None:
            self.calib_window.on_features(f)
            return
        if self.calibration is None:
            return
        screen_pt = None
        if f.gaze_valid:
            x, y = self.calibration.predict(f.vector)
            screen_pt = self.filter(f.t, x, y)
        self.process(f.t, f.face_present, screen_pt, f)

    def _on_mouse_tick(self) -> None:
        pos = QCursor.pos()
        self.process(time.monotonic(), True, (float(pos.x()), float(pos.y())))

    def process(self, t: float, face: bool, screen_pt: tuple[float, float] | None,
                features: FaceFeatures | None = None) -> None:
        vp = self.view.viewport()
        layout_pt = None
        if screen_pt is not None:
            local = vp.mapFromGlobal(QPoint(int(screen_pt[0]), int(screen_pt[1])))
            if vp.rect().adjusted(-60, -60, 60, 60).contains(local):   # looking at the page area
                layout_pt = (local.x() + self.view.horizontalScrollBar().value(), local.y() + self.view.scroll_y)

        out = self.tracker.update(t, layout_pt)
        lines = self.view.layout_lines
        ln = lines[out.line_id] if out.line_id is not None and out.line_id < len(lines) else None
        nxt = lines[ln.id + 1] if ln is not None and ln.id + 1 < len(lines) else None
        frame = Frame(t, face, out, (ln.cy - self.view.scroll_y) if ln else None,
                      ln.page if ln else None, bool(ln and ln.last_on_page),
                      self.view.shown_page(), vp.height(), self.mode,
                      (nxt.cy - self.view.scroll_y) if nxt else None)
        status, actions = self.controller.update(frame)

        for a in actions:
            self._undo_y = self.view.scroll_y
            if a.kind == "scroll_by":
                self.view.smooth_scroll_by(a.amount)
                self.tracker.suppress(t + SCROLL_SETTLE_S)
            elif a.kind == "next_page":
                self.view.next_page()
                self.tracker.suppress(t + PAGE_SETTLE_S)
                self.show_toast("Page turned · press U to undo")

        self._set_status(status)
        pages = self.view.pages
        pages.highlight = ln if (self.highlight_on and self.mode is not Mode.PAUSED) else None
        if pages.show_debug:
            pages.gaze = QPointF(*layout_pt) if layout_pt else None
        pages.update()

        if self.recorder:
            self.recorder.sample(
                t=t, face=face, mode=self.mode.value, scroll=self.view.scroll_y,
                shown_page=frame.shown_page,
                feat=features.vector.tolist() if features is not None and features.vector is not None else None,
                screen=list(screen_pt) if screen_pt else None,
                layout=list(layout_pt) if layout_pt else None,
                line=out.line_id, status=status.value, actions=[a.kind for a in actions])

    # ----- shutdown -----
    def closeEvent(self, e) -> None:
        self._save_position()
        if self.worker is not None:
            self.worker.stop()
        if self.recorder:
            self.recorder.close()
        if self.calib_window is not None:
            self.calib_window.close()
        super().closeEvent(e)
