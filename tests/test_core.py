import numpy as np
import pymupdf

from gazereader.calibration import CalibrationSession, GazeCalibration, checkPts, ninePts
from gazereader.features import LEFT_EYE, LEFT_IRIS, NOSE_TIP, RIGHT_EYE, RIGHT_IRIS, BlinkDetector, getFeats
from gazereader.filters import PointFilter
from gazereader.pdf_layout import mkLayout, getLines


def fakeFace(irisDx = 0.0, irisDy = 0.0):
    pts = np.zeros((478, 2))
    pts[:] = (320, 240)
    for eye, iris, cx in ((RIGHT_EYE, RIGHT_IRIS, 280), (LEFT_EYE, LEFT_IRIS, 360)):
        outerX = cx - 20 if eye is RIGHT_EYE else cx + 20
        innerX = cx + 20 if eye is RIGHT_EYE else cx - 20
        pts[eye['outer']] = (outerX, 240)
        pts[eye['inner']] = (innerX, 240)
        pts[eye['top']] = (cx, 232)
        pts[eye['bottom']] = (cx, 248)
        ring = [(cx + 5, 240), (cx, 235), (cx - 5, 240), (cx, 245)]
        for idx, (x, y) in zip(iris, ring):
            pts[idx] = (x + irisDx, y + irisDy)
    pts[NOSE_TIP] = (320, 280)
    return pts


def testIrisShift():
    base, _ = getFeats(fakeFace(), 640, 480)
    right, _ = getFeats(fakeFace(irisDx = 6), 640, 480)
    down, _ = getFeats(fakeFace(irisDy = 4), 640, 480)
    assert abs(base[0]) < 1e-9 and abs(base[1]) < 1e-9
    assert right[0] > 0.1 and abs(right[1]) < 1e-9
    assert down[1] > 0.05


def testBlink():
    b = BlinkDetector()
    for _ in range(20):
        assert not b.update(0.30)
    assert b.update(0.10)
    assert not b.update(0.29)


def testFilter():
    rng = np.random.default_rng(0)
    f = PointFilter()
    raw, res = [], []
    for i in range(300):
        x, y = 500 + rng.normal(0, 30), 400 + rng.normal(0, 30)
        raw.append(x)
        res.append(f(i / 30, x, y)[0])
    assert np.std(res[60:]) < 0.5 * np.std(raw[60:])


def testCalFit(tmp_path):
    rng = np.random.default_rng(0)
    W, H = 1440, 900
    sess = CalibrationSession(W, H)
    for tid, (x, y) in enumerate(ninePts(W, H)):
        u, v = (x - W / 2) / W * 0.4, (y - H / 2) / H * 0.3
        for _ in range(30):
            noise = rng.normal(0, [0.004, 0.004, 0.003, 0.003, 0.003, 0.003, 0.001, 0.005])
            sess.add(tid, (x, y), np.array([u, v, 0.02, 0.3, 0.0, 0.0, 0.2, 0.3]) + noise)

    cal = sess.fit()
    assert cal.looErr < 120, cal.looErr
    px, py = cal.predict(np.array([0.1, -0.05, 0.02, 0.3, 0.0, 0.0, 0.2, 0.3]))
    assert abs(px - (W / 2 + 0.1 / 0.4 * W)) < 80 and abs(py - (H / 2 - 0.05 / 0.3 * H)) < 80

    path = tmp_path / 'cal.json'
    cal.save(path)
    again = GazeCalibration.load(path)
    assert again is not None
    assert np.allclose(again.wx, cal.wx) and np.allclose(again.wy, cal.wy)


def stillHead(W = 1512, H = 982, seed = 0):
    # head barely moves (like real use) + 4 check dots
    rng = np.random.default_rng(seed)
    sess = CalibrationSession(W, H)
    head = np.array([0.02, 0.30, 0.01, -0.05, 0.18])
    dots = [(p, False) for p in ninePts(W, H)] + [(p, True) for p in checkPts(W, H)]
    for tid in range(len(dots)):
        (x, y), isCheck = dots[tid]
        u, v = (x - W / 2) / W * 0.35, (y - H / 2) / H * 0.12
        for _ in range(25):
            eye = np.array([u, v]) + rng.normal(0, [0.012, 0.010])
            hd = head + rng.normal(0, 1e-5, 5)
            openness = 0.30 - 0.05 * (y - H / 2) / H + rng.normal(0, 0.006)
            sess.add(tid, (x, y), np.concatenate([eye, hd, [openness]]), validation = isCheck)
    return sess, head


def testHeadMove():
    # regression test for the first real run (351 px error, frozen status light)
    sess, head = stillHead()
    cal = sess.fit()
    moved = head + np.array([0.01, 0.01, 0.005, 0.005, 0.002])
    x, y = cal.predict(np.concatenate([[0.0, 0.0], moved, [0.30]]))
    assert -200 < x < 1512 + 200 and -200 < y < 982 + 200, (x, y)


def testCheckDots():
    sess, _ = stillHead()
    cal = sess.fit()
    assert np.isfinite(cal.valErr)
    assert cal.err == cal.valErr
    assert cal.valErr < cal.looErr * 1.5
    assert cal.alpha > 0


def testOldCal(tmp_path):
    path = tmp_path / 'old.json'
    path.write_text('{"mean": [0,0,0,0,0,0,0], "std": [1,1,1,1,1,1,1], "weights": [], "screen_w": 1, "screen_h": 1}')
    assert GazeCalibration.load(path) is None


def testLines():
    doc = pymupdf.open()
    page = doc.new_page(width = 600, height = 800)
    for i in range(10):
        page.insert_text((72, 100 + i * 20), f'This is line number {i} of the sample page.', fontsize = 11)
    page2 = doc.new_page(width = 600, height = 800)
    page2.insert_text((72, 100), 'Second page first line of text here.', fontsize = 11)

    lines = getLines(doc)
    assert [len(p) for p in lines] == [10, 1]
    ys = [l.y0 for l in lines[0]]
    assert ys == sorted(ys)

    layout = mkLayout(lines, [(0, 0), (0, 820 * 1.5)], zoom = 1.5)
    assert [l.id for l in layout] == list(range(11))
    assert layout[9].last and layout[10].page == 1
    assert layout[10].y0 > layout[9].y1
