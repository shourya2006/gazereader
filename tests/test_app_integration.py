"""End-to-end: real window (offscreen), real PDF, simulated reading through the full pipeline."""
import os
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6.QtCore import QPoint
from PySide6.QtWidgets import QApplication

from gazereader.controller import Mode, Status
from gazereader.sample import make_sample_pdf


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def window(app, tmp_path, monkeypatch):
    monkeypatch.setattr("gazereader.ui.main_window.SESSIONS_DIR", tmp_path / "sessions")
    from gazereader.ui.main_window import MainWindow
    win = MainWindow(source="mouse", record=True)
    win._mouse_timer.stop()          # we drive the gaze ourselves
    win.resize(1000, 800)
    win.show()
    win.open_pdf(make_sample_pdf(tmp_path / "sample.pdf"))
    app.processEvents()
    win.view.verticalScrollBar().setValue(0)
    app.processEvents()
    yield win
    win.close()


def read_on_screen(win, app, start_line, n_lines, t0=0.0, noise=12.0, seed=0):
    """Look at each line's words left to right, through the real coordinate mapping."""
    rng = np.random.default_rng(seed)
    vp = win.view.viewport()
    t = t0
    for k in range(n_lines):
        ln = win.view.layout_lines[min(start_line + k, len(win.view.layout_lines) - 1)]
        for fx in np.linspace(ln.x0 + 10, ln.x1 - 10, 6):
            for _ in range(8):
                local = QPoint(int(fx + rng.normal(0, noise)),
                               int(ln.cy - win.view.scroll_y + rng.normal(0, noise)))
                g = vp.mapToGlobal(local)
                win.process(t, True, (float(g.x()), float(g.y())))
                app.processEvents()
                t += 1 / 30
                # Animations run on the real clock; let them finish like a real reader would.
                if win.view.auto_scrolling:
                    deadline = time.monotonic() + 1.0
                    while win.view.auto_scrolling and time.monotonic() < deadline:
                        time.sleep(0.02)
                        app.processEvents()
                    t += 0.6
    return t


def test_reading_down_the_page_scrolls_automatically(window, app):
    win = window
    assert len(win.view.layout_lines) > 40
    first_p2 = next(l.id for l in win.view.layout_lines if l.page == 1)
    t = read_on_screen(win, app, 0, first_p2 + 8)   # across a page boundary
    assert win._last_status is Status.FOLLOWING
    assert win.view.scroll_y > 100, "page should have scrolled while reading"
    assert win.tracker.line_id is not None and win.tracker.line_id >= first_p2 + 5
    # The current line should have been kept in the comfortable part of the view.
    ln = win.view.layout_lines[win.tracker.line_id]
    assert ln.cy - win.view.scroll_y < 0.75 * win.view.viewport().height()
    assert win.recorder.path.exists()


def test_paused_mode_never_scrolls(window, app):
    win = window
    win.set_mode(Mode.PAUSED)
    read_on_screen(win, app, 0, 25)
    assert win.view.scroll_y == 0
    assert win._last_status is Status.PAUSED


def test_page_mode_turns_page_at_end(window, app):
    win = window
    win.set_mode(Mode.PAGE)
    app.processEvents()
    first_page = [l for l in win.view.layout_lines if l.page == 0]
    read_on_screen(win, app, 0, len(first_page) + 2)
    import time
    time.sleep(0.4)
    app.processEvents()
    assert win.view.shown_page() >= 1


def test_recording_replays(window, app):
    from gazereader.recorder import replay
    win = window
    read_on_screen(win, app, 0, 20)
    win.recorder.close()
    counts = replay(win.recorder.path)
    assert counts["samples"] > 500 and counts["sweep"] >= 10 and counts["scroll_by"] >= 1
