import numpy as np

from gazereader.sim import mkLines, readSim, stare
from gazereader.tracker import ReadingTracker


def run(tracker, trace):
    res = []
    for t, g, *rest in trace:
        res.append((t, tracker.update(t, g), rest[0] if rest else None))
    return res


def testFollow():
    lines = mkLines(40)
    tr = ReadingTracker(lines)
    res = run(tr, readSim(lines, start = 2, count = 25, ny = 28))   # ~1 line of noise
    pairs = [(o.lineId, true) for _, o, true in res if o.lineId is not None]
    exact = np.mean([lid == true for lid, true in pairs])
    within = np.mean([abs(lid - true) <= 1 for lid, true in pairs])
    assert exact > 0.75, exact
    assert within > 0.95, within
    assert abs(tr.lineId - 26) <= 1


def testBias():
    lines = mkLines(40)
    tr = ReadingTracker(lines)
    tr.jumpTo(5)
    res = run(tr, readSim(lines, start = 5, count = 10, bias = 25, ny = 10))
    assert sum(o.event == 'sweep' for _, o, _ in res) >= 8
    assert abs(tr.lineId - 14) <= 2


def testGlance():
    lines = mkLines(40)
    tr = ReadingTracker(lines)
    res = run(tr, readSim(lines, start = 5, count = 3))
    t = res[-1][0]
    assert tr.lineId in (6, 7, 8)
    before = tr.lineId
    far = lines[30]
    for tt, g in stare(far.cx, far.cy, 0.6, t0 = t + 0.03):   # 0.6 s peek at line 30
        tr.update(tt, g)
    assert tr.lineId == before


def testReread():
    lines = mkLines(40)
    tr = ReadingTracker(lines)
    tr.jumpTo(20)
    back = lines[12]
    for tt, g in stare(back.cx, back.cy, 2.0, t0 = 0.0, noise = 10):
        tr.update(tt, g)
    assert abs(tr.lineId - 12) <= 1


def testGazeLost():
    lines = mkLines(40)
    tr = ReadingTracker(lines)
    res = run(tr, readSim(lines, start = 0, count = 2))
    t = res[-1][0]
    assert res[-1][1].reading
    assert not tr.update(t + 1.0, None).reading


def testSuppress():
    lines = mkLines(40)
    tr = ReadingTracker(lines)
    tr.jumpTo(10)
    tr.suppress(1.0)
    far = lines[35]
    for tt, g in stare(far.cx, far.cy, 0.9, t0 = 0.0):
        tr.update(tt, g)
    assert tr.lineId == 10


def testDriftX():
    # gaze reads 200 px too far right (like the first real session): drift gets learned and removed
    lines = mkLines(40)
    tr = ReadingTracker(lines)
    res = run(tr, readSim(lines, start = 2, count = 25, ny = 28, bx = 200))
    pairs = [(o.lineId, true) for _, o, true in res if o.lineId is not None]
    assert np.mean([lid == true for lid, true in pairs]) > 0.85
    assert abs(tr.bx - 200) < 60, tr.bx


def testColumns():
    # two columns: after the left column's last line, reading continues at the top of the right one
    from gazereader.pdf_layout import LayoutLine
    lines = []
    for col, (x0, x1) in enumerate(((100, 450), (550, 900))):
        for i in range(12):
            y0 = 50 + i * 28
            lines.append(LayoutLine(len(lines), 0, x0, y0, x1, y0 + 20, col == 1 and i == 11))
    tr = ReadingTracker(lines)
    run(tr, readSim(lines, start = 0, count = 20, ny = 20))
    assert tr.lineId is not None and tr.lineId >= 17, tr.lineId
