import numpy as np
import pymupdf

from gazereader.calibration import CalibrationSession, GazeCalibration, nine_point_targets
from gazereader.features import (LEFT_EYE, LEFT_IRIS, NOSE_TIP, RIGHT_EYE, RIGHT_IRIS,
                                 BlinkDetector, compute_features)
from gazereader.filters import PointFilter
from gazereader.pdf_layout import build_layout, extract_lines


# ---------- features ----------
def synthetic_face(iris_dx=0.0, iris_dy=0.0):
    pts = np.zeros((478, 2))
    pts[:] = (320, 240)
    for eye, iris, cx in ((RIGHT_EYE, RIGHT_IRIS, 280), (LEFT_EYE, LEFT_IRIS, 360)):
        outer_x = cx - 20 if eye is RIGHT_EYE else cx + 20
        inner_x = cx + 20 if eye is RIGHT_EYE else cx - 20
        pts[eye["outer"]] = (outer_x, 240)
        pts[eye["inner"]] = (inner_x, 240)
        pts[eye["top"]] = (cx, 232)
        pts[eye["bottom"]] = (cx, 248)
        ring = [(cx + 5, 240), (cx, 235), (cx - 5, 240), (cx, 245)]
        for idx, (x, y) in zip(iris, ring):
            pts[idx] = (x + iris_dx, y + iris_dy)
    pts[NOSE_TIP] = (320, 280)
    return pts


def test_iris_shift_moves_features_consistently_for_both_eyes():
    base, _ = compute_features(synthetic_face(), 640, 480)
    right, _ = compute_features(synthetic_face(iris_dx=6), 640, 480)
    down, _ = compute_features(synthetic_face(iris_dy=4), 640, 480)
    assert abs(base[0]) < 1e-9 and abs(base[1]) < 1e-9
    assert right[0] > 0.1 and abs(right[1]) < 1e-9
    assert down[1] > 0.05


def test_blink_detector_flags_closed_eyes_only():
    b = BlinkDetector()
    for _ in range(20):
        assert not b.update(0.30)
    assert b.update(0.10)
    assert not b.update(0.29)


# ---------- filter ----------
def test_point_filter_reduces_jitter():
    rng = np.random.default_rng(0)
    f = PointFilter()
    raw, out = [], []
    for i in range(300):
        x, y = 500 + rng.normal(0, 30), 400 + rng.normal(0, 30)
        raw.append(x)
        out.append(f(i / 30, x, y)[0])
    assert np.std(out[60:]) < 0.5 * np.std(raw[60:])


# ---------- calibration ----------
def test_calibration_recovers_a_known_mapping(tmp_path):
    rng = np.random.default_rng(0)
    W, H = 1440, 900
    sess = CalibrationSession(W, H)
    for tid, (x, y) in enumerate(nine_point_targets(W, H)):
        u, v = (x - W / 2) / W * 0.4, (y - H / 2) / H * 0.3   # "true" eye response
        for _ in range(30):
            vec = np.array([u, v, 0.02, 0.3, 0.0, 0.0, 0.2]) + rng.normal(0, [0.004, 0.004, 0.003, 0.003, 0.003, 0.003, 0.001])
            sess.add(tid, (x, y), vec)
    cal = sess.fit()
    assert cal.loo_error_px < 120, cal.loo_error_px
    px, py = cal.predict(np.array([0.1, -0.05, 0.02, 0.3, 0.0, 0.0, 0.2]))
    assert abs(px - (W / 2 + 0.1 / 0.4 * W)) < 80 and abs(py - (H / 2 - 0.05 / 0.3 * H)) < 80
    path = tmp_path / "cal.json"
    cal.save(path)
    again = GazeCalibration.load(path)
    assert again is not None and np.allclose(again.weights, cal.weights)


# ---------- pdf layout ----------
def test_extracts_lines_in_reading_order_and_builds_layout():
    doc = pymupdf.open()
    page = doc.new_page(width=600, height=800)
    for i in range(10):
        page.insert_text((72, 100 + i * 20), f"This is line number {i} of the sample page.", fontsize=11)
    page2 = doc.new_page(width=600, height=800)
    page2.insert_text((72, 100), "Second page first line of text here.", fontsize=11)
    lines = extract_lines(doc)
    assert [len(p) for p in lines] == [10, 1]
    ys = [l.y0 for l in lines[0]]
    assert ys == sorted(ys)
    layout = build_layout(lines, [(0, 0, 1.0), (0, 820 * 1.5, 1.0)], zoom=1.5)
    assert [l.id for l in layout] == list(range(11))
    assert layout[9].last_on_page and layout[10].page == 1
    assert layout[10].y0 > layout[9].y1
