"""Reading tracker: which text line is the person reading right now?

Webcam gaze is only accurate to a few lines, so we don't trust "where the dot
is" on its own. We combine two signals:

1. Return sweeps (relative). When you finish a line, your eyes jump far to the
   left to start the next one. Each sweep moves us forward exactly one line,
   no matter how noisy the vertical estimate is.
2. Resync (absolute). If the gaze sits clearly on a different line for a
   while (jumping back to re-read, skipping ahead), we move there. Short
   glances are ignored, so peeking at a figure doesn't count as reading it.

Works in the viewer's layout coordinates (pages stacked vertically), so
scrolling doesn't change line positions.
"""
from __future__ import annotations

from bisect import bisect_left
from collections import deque
from dataclasses import dataclass

import numpy as np

from .pdf_layout import LayoutLine


@dataclass
class TrackerParams:
    history_s: float = 2.5
    init_hold_s: float = 0.5        # steady gaze needed to pick the first line
    resync_window_s: float = 0.8    # median window for the absolute estimate
    big_jump_lines: int = 3         # disagreement this large...
    big_jump_hold_s: float = 1.0    # ...held this long -> resync
    small_jump_hold_s: float = 3.0  # 1-2 line disagreement held this long -> resync
    sweep_window_s: float = 0.4
    sweep_min_frac: float = 0.35    # leftward jump, as a fraction of line width
    sweep_min_px: float = 120.0
    sweep_debounce_s: float = 0.6
    on_text_window_s: float = 1.0
    on_text_fraction: float = 0.6
    off_text_lines: float = 4.0     # further than this from any line = not on text
    gaze_timeout_s: float = 0.6     # no valid gaze for this long = not reading


@dataclass(frozen=True)
class TrackerOutput:
    line_id: int | None
    progress: float      # 0..1, how far along the current line the gaze is
    reading: bool        # gaze is on the text, near the current line
    event: str | None    # "init" | "sweep" | "resync" | None


class ReadingTracker:
    def __init__(self, lines: list[LayoutLine] | None = None, params: TrackerParams | None = None):
        self.p = params or TrackerParams()
        self.lines: list[LayoutLine] = []
        self.line_id: int | None = None
        self.set_lines(lines or [])
        self.reset()

    # ----- setup -----
    def set_lines(self, lines: list[LayoutLine]) -> None:
        """Call whenever the layout changes (zoom, resize, mode). Keeps the current line."""
        self.lines = lines
        self._line_h = float(np.median([l.height for l in lines])) if lines else 16.0
        self._by_cy = sorted(range(len(lines)), key=lambda i: lines[i].cy)
        self._cys = [lines[i].cy for i in self._by_cy]
        if self.line_id is not None and self.line_id >= len(lines):
            self.line_id = None

    def reset(self) -> None:
        self.line_id = None
        self._hist: deque[tuple[float, float, float]] = deque()
        self._disagree_since: float | None = None
        self._offsets: deque[tuple[float, int]] = deque()
        self._last_sweep_t = -1e9
        self._last_valid_t = -1e9
        self._suppress_until = -1e9
        self._first_t: float | None = None

    def suppress(self, until_t: float) -> None:
        """Ignore gaze until `until_t` (e.g. while the page is scrolling)."""
        self._suppress_until = until_t
        self._hist.clear()
        self._offsets.clear()
        self._disagree_since = None

    def jump_to(self, line_id: int) -> None:
        if 0 <= line_id < len(self.lines):
            self.line_id = line_id
            self._disagree_since = None
            self._offsets.clear()

    # ----- geometry helpers -----
    def nearest_line(self, x: float, y: float) -> tuple[int | None, float]:
        """Nearest line to (x, y), preferring lines that span x. Returns (id, distance in lines)."""
        if not self.lines:
            return None, float("inf")
        k = bisect_left(self._cys, y)
        lo, hi = max(0, k - 12), min(len(self._cys), k + 12)
        best, best_d = None, float("inf")
        for j in range(lo, hi):
            ln = self.lines[self._by_cy[j]]
            margin = 0.15 * ln.width
            dx = 0.0 if ln.x0 - margin <= x <= ln.x1 + margin else min(abs(x - ln.x0), abs(x - ln.x1))
            d = abs(y - ln.cy) + 3.0 * dx   # strongly prefer the right column
            if d < best_d:
                best, best_d = ln.id, d
        return best, best_d / self._line_h

    # ----- main update -----
    def update(self, t: float, gaze: tuple[float, float] | None) -> TrackerOutput:
        p = self.p
        if t < self._suppress_until:
            return self._output(reading=self.line_id is not None, event=None)

        if gaze is not None:
            self._hist.append((t, gaze[0], gaze[1]))
            self._last_valid_t = t
            if self._first_t is None:
                self._first_t = t
        while self._hist and self._hist[0][0] < t - p.history_s:
            self._hist.popleft()

        if not self._hist or t - self._last_valid_t > p.gaze_timeout_s:
            self._disagree_since = None
            return self._output(reading=False, event=None)

        event = None
        recent = [(x, y) for (tt, x, y) in self._hist if tt >= t - p.resync_window_s]
        mx, my = np.median(recent, axis=0)
        cand, cand_dist = self.nearest_line(mx, my)
        on_text = cand is not None and cand_dist <= p.off_text_lines

        # 1) First line
        if self.line_id is None:
            span = self._hist[-1][0] - self._hist[0][0]
            if on_text and span >= p.init_hold_s:
                self.line_id = cand
                event = "init"
            return self._output(reading=self.line_id is not None and on_text, event=event)

        # 2) Return sweep -> next line
        if gaze is not None and self._detect_sweep(t):
            if self.line_id + 1 < len(self.lines):
                self.line_id += 1
                event = "sweep"
            self._last_sweep_t = t
            self._disagree_since = None

        # 3a) Big resync: gaze clearly and persistently sits several lines away
        #     (jumping back to re-read, skipping ahead).
        elif on_text and cand is not None and abs(cand - self.line_id) >= p.big_jump_lines:
            if self._disagree_since is None:
                self._disagree_since = t
            elif t - self._disagree_since >= p.big_jump_hold_s:
                self.line_id = cand
                event = "resync"
                self._disagree_since = None
                self._offsets.clear()
        else:
            self._disagree_since = None

        # 3b) Small drift correction: if over the last few seconds the gaze has sat,
        #     on balance, one or two lines away from where we think we are, shift.
        #     Using the median offset means noise can't keep resetting this.
        if on_text and cand is not None and event is None:
            self._offsets.append((t, cand - self.line_id))
            while self._offsets and self._offsets[0][0] < t - p.small_jump_hold_s:
                self._offsets.popleft()
            span = self._offsets[-1][0] - self._offsets[0][0]
            if span >= 0.9 * p.small_jump_hold_s:
                shift = int(round(float(np.median([o for _, o in self._offsets]))))
                if shift != 0 and 0 <= self.line_id + shift < len(self.lines):
                    self.line_id += shift
                    event = "resync"
                    self._offsets.clear()

        return self._output(reading=self._on_text_recently(t), event=event)

    # ----- internals -----
    def _detect_sweep(self, t: float) -> bool:
        p = self.p
        if t - self._last_sweep_t < p.sweep_debounce_s:
            return False
        ln = self.lines[self.line_id]
        window = [(tt, x, y) for (tt, x, y) in self._hist if tt >= t - p.sweep_window_s]
        if len(window) < 3:
            return False
        i_peak = int(np.argmax([x for _, x, _ in window]))
        if i_peak >= len(window) - 1:
            return False
        _, x_peak, _ = window[i_peak]
        # Use medians of a few samples so one noisy frame can't fake or block a sweep.
        y_peak = float(np.median([y for _, _, y in window[max(0, i_peak - 2):i_peak + 1]]))
        x_now = float(np.median([x for _, x, _ in window[-3:]]))
        y_now = float(np.median([y for _, _, y in window[-3:]]))
        jump = x_peak - x_now
        min_jump = max(p.sweep_min_frac * ln.width, p.sweep_min_px)
        dy = (y_now - y_peak) / self._line_h
        nxt = self.lines[self.line_id + 1] if self.line_id + 1 < len(self.lines) else None
        lands_on_next = nxt is not None and abs(y_now - nxt.cy) <= 1.5 * self._line_h
        return (
            jump >= min_jump
            and x_peak >= ln.x0 + 0.5 * ln.width   # we were at the end of the line
            and x_now <= ln.x0 + 0.5 * ln.width    # and landed near the start
            # roughly one line down, or onto the next line wherever it is (e.g. next page)
            and (-1.5 <= dy <= 3.5 or lands_on_next)
        )

    def _on_text_recently(self, t: float) -> bool:
        p = self.p
        ln = self.lines[self.line_id]
        pts = [(x, y) for (tt, x, y) in self._hist if tt >= t - p.on_text_window_s]
        if not pts:
            return False
        near = sum(
            1 for x, y in pts
            if ln.x0 - 0.2 * ln.width <= x <= ln.x1 + 0.2 * ln.width
            and abs(y - ln.cy) <= p.off_text_lines * self._line_h
        )
        return near / len(pts) >= p.on_text_fraction

    def _progress(self) -> float:
        if self.line_id is None or not self._hist:
            return 0.0
        ln = self.lines[self.line_id]
        t_last = self._hist[-1][0]
        xs = [x for (tt, x, _) in self._hist if tt >= t_last - 0.25]
        return float(np.clip((np.median(xs) - ln.x0) / max(ln.width, 1.0), 0.0, 1.0))

    def _output(self, reading: bool, event: str | None) -> TrackerOutput:
        return TrackerOutput(self.line_id, self._progress(), reading, event)
