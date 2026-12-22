# Which text line is the person reading right now?
#
# Webcam gaze is only good to a few lines, so two signals are combined:
#   sweeps - at the end of a line the eyes jump far left; each sweep = next line
#   resync - if the gaze clearly sits on another line for a while, move there
# It also learns the gaze's drift while you read (bx, by) and subtracts it:
#   x - over a few seconds your gaze should centre on the column you're reading
#   y - after each sweep, the line you just finished tells how far off you were
# Works in layout coordinates (pages stacked), so scrolling doesn't move lines.
from bisect import bisect_left
from collections import deque

import numpy as np


class TrackerParams:
    def __init__(self):
        self.histS = 2.5
        self.initS = 0.3        # steady gaze needed to pick the first line
        self.winS = 0.8    # median window for the absolute estimate
        self.bigN = 3       # this many lines away...
        self.bigS = 0.6     # ...for this long -> resync
        self.smallS = 3.0   # 1-2 lines away on balance for this long -> resync
        self.sweepWin = 0.4
        self.sweepFrac = 0.35    # leftward jump as a fraction of the line width
        self.sweepPx = 120.0
        self.debounce = 0.45
        self.textWin = 1.0
        self.textFrac = 0.5
        self.offN = 4.0     # further than this from any line = not on text
        self.offPx = 150.0     # ...but never tighter than this many pixels (small text)
        self.timeout = 0.6     # no gaze for this long = not reading
        self.biasWin = 6.0     # seconds of reading used for the x drift
        self.xRate = 0.15      # how fast the x drift estimate moves
        self.yRate = 0.0       # y drift learning off: a 1-line offset is unobservable and can lock in errors
        self.maxBx = 0.6       # max x drift, in line widths
        self.maxBy = 5.0       # max y drift, in lines


class TrackerOutput:
    def __init__(self, lineId, prog, reading, event):
        self.lineId = lineId
        self.prog = prog   # 0..1 along the current line
        self.reading = reading
        self.event = event         # 'init' | 'sweep' | 'resync' | None


class ReadingTracker:
    def __init__(self, lines = None, params = None):
        self.p = params or TrackerParams()
        self.lines = []
        self.lineId = None
        self.setLines(lines or [])
        self.reset()

    def setLines(self, lines):
        # call whenever the layout changes; keeps the current line
        self.lines = lines
        self.lineH = float(np.median([l.height for l in lines])) if lines else 16.0
        self.byCy = sorted(range(len(lines)), key = lambda i: lines[i].cy)
        self.cys = [lines[i].cy for i in self.byCy]
        if self.lineId is not None and self.lineId >= len(lines):
            self.lineId = None

    def reset(self):
        self.lineId = None
        self.hist = deque()
        self.offs = deque()
        self.since = None
        self.sweepT = -1e9
        self.seenT = -1e9
        self.until = -1e9
        self.bx = 0.0
        self.by = 0.0
        self.raw = deque()     # (t, raw x, lineId) for the x drift
        self.lineYs = []       # corrected y samples on the current line
        self.biasT = -1e9

    def suppress(self, until):
        # ignore gaze while the page is moving
        self.until = until
        self.hist.clear()
        self.offs.clear()
        self.since = None

    def jumpTo(self, lineId):
        if 0 <= lineId < len(self.lines):
            self.lineId = lineId
            self.since = None
            self.offs.clear()

    def nearest(self, x, y):
        if not self.lines:
            return None, float('inf')

        k = bisect_left(self.cys, y)
        best, bestD = None, float('inf')
        for j in range(max(0, k - 12), min(len(self.cys), k + 12)):
            ln = self.lines[self.byCy[j]]
            margin = 0.15 * ln.width
            dx = 0.0 if ln.x0 - margin <= x <= ln.x1 + margin else min(abs(x - ln.x0), abs(x - ln.x1))
            d = abs(y - ln.cy) + 3.0 * dx   # strongly prefer the right column
            if d < bestD:
                best, bestD = ln.id, d
        return best, bestD / self.lineH

    def update(self, t, gaze = None):
        p = self.p
        if t < self.until:
            return self.output(self.lineId is not None, None)

        if gaze is not None:
            self.raw.append((t, gaze[0], self.lineId))
            gaze = (gaze[0] - self.bx, gaze[1] - self.by)
            self.hist.append((t, gaze[0], gaze[1]))
            self.seenT = t
            if self.lineId is not None:
                self.lineYs.append(gaze[1])
        while self.hist and self.hist[0][0] < t - p.histS:
            self.hist.popleft()
        while self.raw and self.raw[0][0] < t - p.biasWin:
            self.raw.popleft()

        if not self.hist or t - self.seenT > p.timeout:
            self.since = None
            return self.output(False, None)

        event = None
        recent = [(x, y) for tt, x, y in self.hist if tt >= t - p.winS]
        mx, my = np.median(recent, axis = 0)
        cand, dist = self.nearest(mx, my)
        near = cand is not None and dist <= p.offN


        # first line
        if self.lineId is None:
            span = self.hist[-1][0] - self.hist[0][0]
            if near and span >= p.initS:
                self.lineId = cand
                event = 'init'
            return self.output(self.lineId is not None and near, event)


        prev = self.lineId

        # return sweep -> next line
        if gaze is not None and self.isSweep(t):
            if self.lineId + 1 < len(self.lines):
                self.lineId += 1
                event = 'sweep'
            self.sweepT = t
            self.since = None

        # big resync: gaze sits several lines away for a while (re-reading, skipping)
        elif near and cand is not None and abs(cand - self.lineId) >= p.bigN:
            if self.since is None:
                self.since = t
            elif t - self.since >= p.bigS:
                self.lineId = cand
                event = 'resync'
                self.since = None
                self.offs.clear()
        else:
            self.since = None


        # small drift: median offset over the last few seconds, so noise can't reset it
        if near and cand is not None and event is None:
            self.offs.append((t, cand - self.lineId))
            while self.offs and self.offs[0][0] < t - p.smallS:
                self.offs.popleft()
            span = self.offs[-1][0] - self.offs[0][0]
            if span >= 0.9 * p.smallS:
                shift = int(round(float(np.median([o for _, o in self.offs]))))
                if shift != 0 and 0 <= self.lineId + shift < len(self.lines):
                    self.lineId += shift
                    event = 'resync'
                    self.offs.clear()

        self.fixBias(t, event, prev)
        return self.output(self.onText(t), event)

    def fixBias(self, t, event, prev):
        p = self.p
        w = float(np.median([l.width for l in self.lines]))

        # x: where the gaze sits on average vs the middle of the line being read
        if t - self.biasT >= 0.5:
            self.biasT = t
            dxs = [x - self.lines[lid].cx for _, x, lid in self.raw if lid is not None]
            if len(dxs) >= 45:
                target = float(np.median(dxs))
                self.bx += p.xRate * (target - self.bx)
                self.bx = max(-p.maxBx * w, min(p.maxBx * w, self.bx))

        # y: a sweep confirms which line was just read, so its error is the drift left over
        if event == 'sweep' and prev is not None and len(self.lineYs) >= 10:
            res = float(np.median(self.lineYs)) - self.lines[prev].cy
            self.by += p.yRate * res
            self.by = max(-p.maxBy * self.lineH, min(p.maxBy * self.lineH, self.by))
        if event is not None:
            self.lineYs = []

    def isSweep(self, t):
        p = self.p
        if t - self.sweepT < p.debounce:
            return False

        ln = self.lines[self.lineId]
        window = [(tt, x, y) for tt, x, y in self.hist if tt >= t - p.sweepWin]
        if len(window) < 3:
            return False

        ip = int(np.argmax([x for _, x, _ in window]))
        if ip >= len(window) - 1:
            return False

        # medians of a few samples so one noisy frame can't fake or block a sweep
        xPeak = window[ip][1]
        yPeak = float(np.median([y for _, _, y in window[max(0, ip - 2):ip + 1]]))
        xNow = float(np.median([x for _, x, _ in window[-3:]]))
        yNow = float(np.median([y for _, _, y in window[-3:]]))

        jump = xPeak - xNow
        need = max(p.sweepFrac * ln.width, p.sweepPx)
        dy = (yNow - yPeak) / self.lineH
        nxt = self.lines[self.lineId + 1] if self.lineId + 1 < len(self.lines) else None
        onNext = nxt is not None and abs(yNow - nxt.cy) <= 1.5 * self.lineH

        mid = ln.x0 + 0.5 * ln.width
        # was at the end of the line, landed near the start, about one line down
        # (or onto the next line wherever it is, e.g. the next page)
        sweep = jump >= need and xPeak >= mid and xNow <= mid and (-1.5 <= dy <= 3.5 or onNext)

        # two columns: from the end of the left column's last line to the top of the right one
        col = nxt is not None and nxt.x0 > mid and xPeak >= mid \
            and abs(xNow - nxt.x0) <= 0.4 * nxt.width and abs(yNow - nxt.cy) <= 3 * self.lineH
        return sweep or col

    def onText(self, t):
        p = self.p
        ln = self.lines[self.lineId]
        pts = [(x, y) for tt, x, y in self.hist if tt >= t - p.textWin]
        if not pts:
            return False

        tol = max(p.offN * self.lineH, p.offPx)
        cnt = 0
        for x, y in pts:
            if ln.x0 - 0.2 * ln.width <= x <= ln.x1 + 0.2 * ln.width and abs(y - ln.cy) <= tol:
                cnt += 1
        return cnt / len(pts) >= p.textFrac

    def prog(self):
        if self.lineId is None or not self.hist:
            return 0.0
        ln = self.lines[self.lineId]
        last = self.hist[-1][0]
        xs = [x for tt, x, _ in self.hist if tt >= last - 0.25]
        return float(np.clip((np.median(xs) - ln.x0) / max(ln.width, 1.0), 0.0, 1.0))

    def output(self, reading, event):
        return TrackerOutput(self.lineId, self.prog(), reading, event)
