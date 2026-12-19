# Decides when the page moves and what the status light shows.
# Rules: only act while clearly reading, when in doubt wait,
# and after any interruption wait until reading resumes.
from enum import Enum


class Mode(Enum):
    SCROLL = 'scroll'
    PAGE = 'page'
    PAUSED = 'paused'


class Status(Enum):
    FOLLOWING = 'Following'
    WAITING = 'Waiting'
    PAUSED = 'Paused'
    NO_FACE = "Can't see you"
    NOT_SET_UP = 'Not set up · press C'


class Action:
    def __init__(self, kind, amt = 0.0):
        self.kind = kind   # 'scrollBy' | 'nextPg'
        self.amt = amt

    def __repr__(self):
        return f'Action({self.kind}, {self.amt:.0f})'


class ControllerParams:
    def __init__(self):
        self.low = 0.75       # line below 75% of the view -> too low
        self.high = 0.2       # line above 20% of the view -> too high
        self.target = 0.5     # either way, bring it back to the middle
        self.cooldown = 0.9   # min time between automatic actions
        self.lostS = 0.5
        self.waitS = 0.8
        self.resumeS = 0.8    # reading this long after an interruption -> following
        self.turnAt = 0.65    # on the last line, this far along...
        self.turnS = 0.5      # ...for this long -> next page
        self.hiddenAt = 0.92  # next line counts as hidden below this fraction of the view
        self.endAt = 0.6


class Frame:
    def __init__(self, t, face, tracker, lineY, page, last,
                 shown, vh, mode, nextY = None):
        self.t = t
        self.face = face
        self.tracker = tracker               # TrackerOutput
        self.lineY = lineY           # current line centre, viewport pixels from the top
        self.page = page
        self.last = last
        self.shown = shown
        self.vh = vh
        self.mode = mode
        self.nextY = nextY


class Controller:
    def __init__(self, params = None):
        self.p = params or ControllerParams()
        self.status = Status.WAITING
        self.noFaceT = None
        self.noReadT = None
        self.readT = None
        self.actT = -1e9
        self.endT = None

    def manual(self, t):
        # the user moved the page by hand: hold off automatic actions for a bit
        self.actT = t

    def update(self, f):
        p = self.p
        if f.mode is Mode.PAUSED:
            self.status = Status.PAUSED
            self.readT = None
            return self.status, []


        if not f.face:
            self.noFaceT = self.noFaceT or f.t
            self.readT = None
            if f.t - self.noFaceT >= p.lostS:
                self.status = Status.NO_FACE
            elif self.status is Status.FOLLOWING:
                self.status = Status.WAITING
            return self.status, []
        self.noFaceT = None


        reading = f.tracker.reading and f.tracker.lineId is not None
        if not reading:
            self.noReadT = self.noReadT or f.t
            self.readT = None
            self.endT = None
            if f.t - self.noReadT >= p.waitS or self.status is not Status.FOLLOWING:
                self.status = Status.WAITING
            return self.status, []
        self.noReadT = None
        self.readT = self.readT or f.t

        if self.status is not Status.FOLLOWING:
            if f.t - self.readT < p.resumeS:
                return self.status, []
            self.status = Status.FOLLOWING


        if f.t - self.actT < p.cooldown:
            return self.status, []

        res = []
        if f.mode is Mode.SCROLL and f.lineY is not None:
            # line drifted to an edge (reading down, or going back up to re-read): centre it
            if f.lineY > p.low * f.vh or f.lineY < p.high * f.vh:
                res.append(Action('scrollBy', f.lineY - p.target * f.vh))
            elif f.nextY is not None and f.nextY > p.hiddenAt * f.vh \
                    and f.tracker.prog >= p.endAt:
                # next line is out of view (big gap before the next page): bring it in
                res.append(Action('scrollBy', f.nextY - p.target * f.vh))

        elif f.mode is Mode.PAGE:
            if f.page is not None and f.page > f.shown:
                res.append(Action('nextPg'))   # a sweep already moved onto the next page
            elif f.last and f.tracker.prog >= p.turnAt:
                self.endT = self.endT or f.t
                if f.t - self.endT >= p.turnS:
                    res.append(Action('nextPg'))
            else:
                self.endT = None

        if res:
            self.actT = f.t
            self.endT = None
        return self.status, res
