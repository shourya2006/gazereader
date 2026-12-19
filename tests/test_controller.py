from gazereader.controller import Controller, Frame, Mode, Status
from gazereader.tracker import TrackerOutput


def frame(t, face = True, reading = True, lineY = 300.0, lineId = 10, prog = 0.3, page = 0,
          last = False, shown = 0, mode = Mode.SCROLL, h = 1000.0, nextY = None):
    return Frame(t, face, TrackerOutput(lineId, prog, reading, None), lineY, page, last, shown, h, mode, nextY)


def settle(c, tEnd = 2.0, **kw):
    t = 0.0
    while t < tEnd:
        c.update(frame(t, **kw))
        t += 0.05
    return t


def testStart():
    c = Controller()
    status, _ = c.update(frame(0.0))
    assert status is Status.WAITING
    settle(c)
    assert c.status is Status.FOLLOWING


def testScroll():
    c = Controller()
    t = settle(c)
    _, actions = c.update(frame(t, lineY = 800))
    assert [a.kind for a in actions] == ['scrollBy']
    assert abs(actions[0].amt - (800 - 500)) < 1e-6   # back to the middle
    _, again = c.update(frame(t + 0.1, lineY = 800))   # cooldown
    assert again == []


def testTooHigh():
    # went back up to re-read: line near the top edge gets centred too
    c = Controller()
    t = settle(c)
    _, actions = c.update(frame(t, lineY = 100))
    assert [a.kind for a in actions] == ['scrollBy']
    assert abs(actions[0].amt - (100 - 500)) < 1e-6


def testNoScroll():
    c = Controller()
    t = settle(c)
    for i, y in enumerate((250, 500, 700)):   # anywhere in the middle band is fine
        _, actions = c.update(frame(t + i, lineY = y))
        assert actions == []


def testLostFace():
    c = Controller()
    t = settle(c)
    for i in range(15):
        status, actions = c.update(frame(t + i * 0.05, face = False, lineY = 900))
        assert actions == []
    assert status is Status.NO_FACE

    t += 1.0
    status, actions = c.update(frame(t, lineY = 900))
    assert status is not Status.FOLLOWING and actions == []


def testLookAway():
    c = Controller()
    t = settle(c)
    for i in range(20):
        status, _ = c.update(frame(t + i * 0.05, reading = False))
    assert status is Status.WAITING


def testPaused():
    c = Controller()
    t = settle(c, mode = Mode.PAUSED)
    status, actions = c.update(frame(t, lineY = 900, mode = Mode.PAUSED))
    assert status is Status.PAUSED and actions == []


def testPageEnd():
    c = Controller()
    t = settle(c, mode = Mode.PAGE)
    kinds = []
    for i in range(15):
        _, actions = c.update(frame(t + i * 0.05, mode = Mode.PAGE, last = True, prog = 0.8))
        kinds += [a.kind for a in actions]
    assert kinds == ['nextPg']


def testPageSweep():
    c = Controller()
    t = settle(c, mode = Mode.PAGE)
    _, actions = c.update(frame(t, mode = Mode.PAGE, page = 1, shown = 0))
    assert [a.kind for a in actions] == ['nextPg']


def testHiddenNext():
    # end of a page with a big gap: next line is below the view, the current one isn't low
    c = Controller()
    t = settle(c)
    _, actions = c.update(frame(t, lineId = 19, prog = 0.8, lineY = 450.0, last = True, h = 770.0, nextY = 1000.0))
    assert [a.kind for a in actions] == ['scrollBy']
    assert abs(actions[0].amt - (1000 - 0.5 * 770)) < 1e-6


def testNoJump():
    c = Controller()
    t = settle(c)
    _, actions = c.update(frame(t, lineId = 19, prog = 0.2, lineY = 450.0, last = True, h = 770.0, nextY = 1000.0))
    assert actions == []
