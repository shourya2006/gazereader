import numpy as np

from gazereader.sim import make_lines, read_lines, stare
from gazereader.tracker import ReadingTracker


def run(tracker, trace):
    outs = []
    for t, g, *rest in trace:
        outs.append((t, tracker.update(t, g), rest[0] if rest else None))
    return outs


def test_follows_reading_line_by_line_despite_vertical_noise():
    lines = make_lines(40)
    tr = ReadingTracker(lines)
    outs = run(tr, read_lines(lines, start=2, count=25, noise_y=28))  # ~1 line of noise
    after_init = [(o.line_id, true) for _, o, true in outs if o.line_id is not None]
    exact = np.mean([lid == true for lid, true in after_init])
    within_one = np.mean([abs(lid - true) <= 1 for lid, true in after_init])
    assert exact > 0.75, exact
    assert within_one > 0.95, within_one
    assert abs(tr.line_id - 26) <= 1


def test_sweeps_carry_reading_even_with_calibration_bias():
    """A constant vertical offset (calibration bias) must not stop line-by-line progress."""
    lines = make_lines(40)
    tr = ReadingTracker(lines)
    tr.jump_to(5)
    outs = run(tr, read_lines(lines, start=5, count=10, bias_y=25, noise_y=10))
    assert sum(o.event == "sweep" for _, o, _ in outs) >= 8
    assert abs(tr.line_id - 14) <= 2


def test_quick_glance_elsewhere_does_not_move_the_line():
    lines = make_lines(40)
    tr = ReadingTracker(lines)
    outs = run(tr, read_lines(lines, start=5, count=3))
    t = outs[-1][0]
    assert tr.line_id in (6, 7, 8)
    before = tr.line_id
    far = lines[30]
    for tt, g in stare(far.cx, far.cy, 0.6, t0=t + 0.03):   # 0.6 s peek at line 30
        tr.update(tt, g)
    assert tr.line_id == before


def test_going_back_to_reread_resyncs_backwards():
    lines = make_lines(40)
    tr = ReadingTracker(lines)
    tr.jump_to(20)
    back = lines[12]
    for tt, g in stare(back.cx, back.cy, 2.0, t0=0.0, noise=10):
        tr.update(tt, g)
    assert abs(tr.line_id - 12) <= 1


def test_not_reading_when_gaze_disappears():
    lines = make_lines(40)
    tr = ReadingTracker(lines)
    outs = run(tr, read_lines(lines, start=0, count=2))
    t = outs[-1][0]
    assert outs[-1][1].reading
    out = tr.update(t + 1.0, None)
    assert not out.reading


def test_suppress_ignores_gaze_during_scroll():
    lines = make_lines(40)
    tr = ReadingTracker(lines)
    tr.jump_to(10)
    tr.suppress(until_t=1.0)
    far = lines[35]
    for tt, g in stare(far.cx, far.cy, 0.9, t0=0.0):
        tr.update(tt, g)
    assert tr.line_id == 10
