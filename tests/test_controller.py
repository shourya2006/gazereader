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
    for i in range(30):   # 1.5 s of not reading (wait kicks in after 1 s)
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


def testDwellNext():
    from gazereader.controller import Dwell
    d = Dwell(holdS = 0.9)
    fired = []
    for i in range(40):   # 1.3 s looking at the bottom-right corner
        _, _, f = d.update(i / 30, (980, 760), 1000, 800)
        if f:
            fired.append(f)
    assert fired == ['next']   # once, not repeatedly


def testDwellGlance():
    from gazereader.controller import Dwell
    d = Dwell(holdS = 0.9)
    fired = []
    for i in range(60):   # reading, with a 0.4 s glance at the corner in the middle
        pt = (980, 760) if 20 <= i < 32 else (500, 400)
        _, _, f = d.update(i / 30, pt, 1000, 800)
        if f:
            fired.append(f)
    assert fired == []


def testDwellRearm():
    from gazereader.controller import Dwell
    d = Dwell(holdS = 0.5)
    fired = []
    pts = [(990, 20)] * 30 + [(500, 400)] * 10 + [(990, 20)] * 30   # look away 0.33 s, then hold again
    for i in range(len(pts)):
        _, _, f = d.update(i / 30, pts[i], 1000, 800)
        if f:
            fired.append(f)
    assert fired == ['prev', 'prev']


def testDwellPast():
    # looking down at the keyboard / up at the menu bar is past the window, not a corner
    from gazereader.controller import Dwell
    d = Dwell()
    fired = []
    for i in range(90):
        pt = (1150, 1000) if i < 45 else (1150, -150)
        _, _, f = d.update(i / 30, pt, 1000, 800)
        if f:
            fired.append(f)
    assert fired == []


def testDwellFlicker():
    # a real hold with gaze noise: a frame or two outside the corner doesn't reset it
    from gazereader.controller import Dwell
    d = Dwell()
    fired = []
    for i in range(45):
        pt = (700, 500) if i % 10 == 5 else (970, 770)
        _, _, f = d.update(i / 30, pt, 1000, 800)
        if f:
            fired.append(f)
    assert fired == ['next']
