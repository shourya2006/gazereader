# The setup screen: starts on click/Space, runs 13 dots, saves samples, returns a calibration.
import os
import time

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import numpy as np
from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtGui import QImage
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

import gazereader.ui.calibration_window as cw
from gazereader.controller import Status
from gazereader.features import FaceFeatures

app = QApplication.instance() or QApplication([])


def feats(u = 0.0, v = 0.0):
    return FaceFeatures(time.monotonic(), True, np.array([u, v, 0.02, 0.3, 0.0, 0.0, 0.2, 0.3]), 0.3, False, 120)


def testSetup(tmp_path, monkeypatch):
    monkeypatch.setattr(cw, 'SETTLE_S', 0.02)
    monkeypatch.setattr(cw, 'COLLECT_S', 0.15)
    monkeypatch.setattr(cw, 'EXTRA_S', 0.05)
    monkeypatch.setattr(cw, 'CALIBRATION_SAMPLES_PATH', tmp_path / 'samples.json')
    win = cw.CalibrationWindow()
    res = []
    win.finished.connect(res.append)
    win.present(app.primaryScreen())
    win.onFeats(feats())
    QTest.mouseClick(win, Qt.MouseButton.LeftButton)   # click starts the dots
    assert win.state == 'dots' and len(win.targets) == 13

    W, H = win.width(), win.height()
    rng = np.random.default_rng(0)
    deadline = time.monotonic() + 20
    while win.state == 'dots' and time.monotonic() < deadline:
        x, y = win.targets[min(win.idx, len(win.targets) - 1)]
        win.onFeats(feats((x - W / 2) / W * 0.3 + rng.normal(0, 0.003), (y - H / 2) / H * 0.1 + rng.normal(0, 0.003)))
        app.processEvents()
        time.sleep(0.005)

    assert win.state == 'result' and win.result is not None
    assert (tmp_path / 'samples.json').exists()
    assert np.isfinite(win.result.valErr)
    QTest.keyClick(win, Qt.Key.Key_Space)   # Space accepts
    assert len(res) == 1


def testNotSetUp(monkeypatch):
    import gazereader.ui.main_window as mw

    class FakeWorker(QObject):
        featsReady = Signal(object)
        frameReady = Signal(QImage)
        failed = Signal(str)
        showFrame = False

        def start(self):
            pass

        def stop(self):
            pass

    monkeypatch.setattr(mw.GazeCalibration, 'load', staticmethod(lambda p: None))
    monkeypatch.setattr(mw.MainWindow, 'calibrate', lambda self: None)
    w = FakeWorker()
    win = mw.MainWindow(source = 'camera', worker = w)
    w.featsReady.emit(feats())
    app.processEvents()
    assert win.st is Status.NOT_SET_UP
    win.close()


def testCloseLate(tmp_path, monkeypatch):
    # frames that arrive while/after the window closes must not crash on the closed recording
    import gazereader.ui.main_window as mw
    from gazereader.calibration import CalibrationSession, ninePts

    class FakeWorker(QObject):
        featsReady = Signal(object)
        frameReady = Signal(QImage)
        failed = Signal(str)
        showFrame = False

        def start(self):
            pass

        def stop(self):
            pass

    sess = CalibrationSession(1512, 982)
    for i, (x, y) in enumerate(ninePts(1512, 982)):
        for _ in range(10):
            sess.add(i, (x, y), np.array([(x - 756) / 3000, (y - 491) / 4000, 0.02, 0.3, 0, 0, 0.2, 0.3]))
    cal = sess.fit()
    monkeypatch.setattr(mw.GazeCalibration, 'load', staticmethod(lambda p: cal))
    monkeypatch.setattr(mw, 'SESSIONS_DIR', tmp_path / 'sessions')
    w = FakeWorker()
    win = mw.MainWindow(source = 'camera', worker = w, record = True)
    w.featsReady.emit(feats())
    rec = win.recorder
    win.close()
    w.featsReady.emit(feats())   # late frame after close
    win.onFeats(feats())         # or one already queued
    assert rec.f.closed
