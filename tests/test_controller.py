from gazereader.controller import Controller, Frame, Mode, Status
from gazereader.tracker import TrackerOutput


def frame(t, *, face=True, reading=True, line_y=300.0, line_id=10, progress=0.3, page=0,
          last=False, shown=0, mode=Mode.SCROLL, h=1000.0):
    return Frame(t, face, TrackerOutput(line_id if reading else line_id, progress, reading, None),
                 line_y, page, last, shown, h, mode)


def settle(c, t_end=2.0, **kw):
    t = 0.0
    while t < t_end:
        c.update(frame(t, **kw))
        t += 0.05
    return t


def test_starts_waiting_then_follows_after_resume_time():
    c = Controller()
    status, _ = c.update(frame(0.0))
    assert status is Status.WAITING
    t = settle(c)
    assert c.status is Status.FOLLOWING


def test_scrolls_when_reading_line_gets_low():
    c = Controller()
    t = settle(c)
    status, actions = c.update(frame(t, line_y=700))
    assert [a.kind for a in actions] == ["scroll_by"]
    assert abs(actions[0].amount - (700 - 330)) < 1e-6
    # cooldown: no second scroll straight away
    _, again = c.update(frame(t + 0.1, line_y=700))
    assert again == []


def test_no_scroll_while_line_is_comfortable():
    c = Controller()
    t = settle(c)
    _, actions = c.update(frame(t, line_y=500))
    assert actions == []


def test_lost_face_stops_everything_and_needs_resume():
    c = Controller()
    t = settle(c)
    for i in range(15):
        status, actions = c.update(frame(t + i * 0.05, face=False, line_y=900))
        assert actions == []
    assert status is Status.NO_FACE
    t += 1.0
    status, actions = c.update(frame(t, line_y=900))
    assert status is not Status.FOLLOWING and actions == []   # waits before acting again


def test_looking_away_goes_waiting():
    c = Controller()
    t = settle(c)
    for i in range(20):
        status, _ = c.update(frame(t + i * 0.05, reading=False))
    assert status is Status.WAITING


def test_paused_mode_never_acts():
    c = Controller()
    t = settle(c, mode=Mode.PAUSED)
    status, actions = c.update(frame(t, line_y=900, mode=Mode.PAUSED))
    assert status is Status.PAUSED and actions == []


def test_page_mode_turns_after_holding_end_of_last_line():
    c = Controller()
    t = settle(c, mode=Mode.PAGE)
    kinds = []
    for i in range(15):
        _, actions = c.update(frame(t + i * 0.05, mode=Mode.PAGE, last=True, progress=0.8))
        kinds += [a.kind for a in actions]
    assert kinds == ["next_page"]


def test_page_mode_turns_when_sweep_reaches_next_page():
    c = Controller()
    t = settle(c, mode=Mode.PAGE)
    _, actions = c.update(frame(t, mode=Mode.PAGE, page=1, shown=0))
    assert [a.kind for a in actions] == ["next_page"]


def test_scrolls_next_line_into_view_when_it_is_hidden():
    """End of a page with a big gap: the next line is below the view, the current one isn't low."""
    c = Controller()
    t = settle(c)
    f = Frame(t, True, TrackerOutput(19, 0.8, True, None), 450.0, 0, True, 0, 770.0, Mode.SCROLL, 1000.0)
    _, actions = c.update(f)
    assert [a.kind for a in actions] == ["scroll_by"]
    assert abs(actions[0].amount - (1000 - 0.33 * 770)) < 1e-6


def test_does_not_jump_ahead_before_reader_reaches_line_end():
    c = Controller()
    t = settle(c)
    f = Frame(t, True, TrackerOutput(19, 0.2, True, None), 450.0, 0, True, 0, 770.0, Mode.SCROLL, 1000.0)
    _, actions = c.update(f)
    assert actions == []
