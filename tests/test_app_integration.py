# End-to-end: real window (offscreen), real PDF, fake reading through the full pipeline.
import os
import time

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import numpy as np
import pytest
from PySide6.QtCore import QPoint
from PySide6.QtWidgets import QApplication

from gazereader.controller import Mode, Status
from gazereader.sample import mkSample


@pytest.fixture(scope = 'module')
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def window(app, tmp_path, monkeypatch):
    monkeypatch.setattr('gazereader.ui.main_window.SESSIONS_DIR', tmp_path / 'sessions')
    from gazereader.ui.main_window import MainWindow
    win = MainWindow(source = 'mouse', record = True)
    win.mouseT.stop()   # the test drives the gaze
    win.resize(1000, 800)
    win.show()
    win.openPdf(mkSample(tmp_path / 'sample.pdf'))
    app.processEvents()
    win.view.verticalScrollBar().setValue(0)
    app.processEvents()
    yield win
    win.close()


def readOn(win, app, start, n, t0 = 0.0, noise = 12.0, seed = 0):
    # look along each line left to right, through the real coordinate mapping
    rng = np.random.default_rng(seed)
    vp = win.view.viewport()
    t = t0
    for k in range(n):
        ln = win.view.lines[min(start + k, len(win.view.lines) - 1)]
        for fx in np.linspace(ln.x0 + 10, ln.x1 - 10, 6):
            for _ in range(8):
                local = QPoint(int(fx + rng.normal(0, noise)), int(ln.cy - win.view.sy + rng.normal(0, noise)))
                g = vp.mapToGlobal(local)
                win.process(t, True, (float(g.x()), float(g.y())))
                app.processEvents()
                t += 1 / 30

                # animations run on the real clock; wait for them like a real reader would
                if win.view.auto:
                    deadline = time.monotonic() + 1.0
                    while win.view.auto and time.monotonic() < deadline:
                        time.sleep(0.02)
                        app.processEvents()
                    t += 0.6
    return t


def testReadScroll(window, app):
    win = window
    assert len(win.view.lines) > 40
    p2 = next(l.id for l in win.view.lines if l.page == 1)
    readOn(win, app, 0, p2 + 8)   # across a page boundary

    assert win.st is Status.FOLLOWING
    assert win.view.sy > 100
    assert win.tracker.lineId is not None and win.tracker.lineId >= p2 + 5
    ln = win.view.lines[win.tracker.lineId]
    y = ln.cy - win.view.sy
    assert 0.2 * win.view.viewport().height() <= y <= 0.75 * win.view.viewport().height()   # kept near the middle
    assert win.recorder.path.exists()


def testDocTop(window, app):
    # the title sits near the top edge, but the page can't scroll up any further:
    # no scroll, no undo point, and tracking isn't paused over and over
    win = window
    readOn(win, app, 0, 1)
    assert win.view.sy == 0
    assert win.undoY is None
    assert win.tracker.until < 0


def testPausedApp(window, app):
    win = window
    win.setMode(Mode.PAUSED)
    readOn(win, app, 0, 25)
    assert win.view.sy == 0
    assert win.st is Status.PAUSED


def testPageTurn(window, app):
    win = window
    win.setMode(Mode.PAGE)
    app.processEvents()
    firstPage = [l for l in win.view.lines if l.page == 0]
    readOn(win, app, 0, len(firstPage) + 2)
    time.sleep(0.4)
    app.processEvents()
    assert win.view.shown() >= 1


def testReplay(window, app):
    from gazereader.recorder import replay
    win = window
    readOn(win, app, 0, 20)
    win.recorder.close()
    cnt = replay(win.recorder.path)
    assert cnt['samples'] > 500 and cnt['sweep'] >= 10 and cnt['scrollBy'] >= 1


def holdCorner(win, app, corner, seconds, t0 = 0.0):
    vp = win.view.viewport()
    x = vp.width() - 20
    y = vp.height() - 20 if corner == 'next' else 20
    t = t0
    for _ in range(int(seconds * 30)):
        g = vp.mapToGlobal(QPoint(x, y))
        win.process(t, True, (float(g.x()), float(g.y())))
        app.processEvents()
        t += 1 / 30
    deadline = time.monotonic() + 1.0
    while win.view.auto and time.monotonic() < deadline:
        time.sleep(0.02)
        app.processEvents()
    return t


def testCornerNext(window, app):
    win = window
    before = win.view.shown()
    holdCorner(win, app, 'next', 1.3)
    assert win.view.shown() == before + 1
    first = next(l.id for l in win.view.lines if l.page == before + 1)
    assert win.tracker.lineId == first   # reading carries on from the top of the new page


def testCornerPrev(window, app):
    win = window
    t = holdCorner(win, app, 'next', 1.3)
    t = holdCorner(win, app, 'prev', 0.3, t)   # leave the bottom corner first
    holdCorner(win, app, 'prev', 1.3, t)
    assert win.view.shown() == 0


def testVideo(window, app, tmp_path):
    # a new recording knows the PDF and page boxes, so the replay shows the real page
    from gazereader.video import render
    win = window
    readOn(win, app, 0, 6)
    win.recorder.close()
    res = render(win.recorder.path, tmp_path / 'replay.mp4')
    assert res['frames'] > 100 and res['realPdf']
    assert (tmp_path / 'replay.mp4').stat().st_size > 10_000
