"""Controller: decides when the page should move, and what the status light shows.

Golden rules (from the product plan):
  * Never surprise the reader: only act while they are clearly reading.
  * When in doubt, wait.
  * After any interruption, wait until reading has resumed before acting again.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from .tracker import TrackerOutput


class Mode(Enum):
    SCROLL = "scroll"
    PAGE = "page"
    PAUSED = "paused"


class Status(Enum):
    FOLLOWING = "Following"
    WAITING = "Waiting"
    PAUSED = "Paused"
    NO_FACE = "Can't see you"


@dataclass(frozen=True)
class Action:
    kind: str          # "scroll_by" | "next_page"
    amount: float = 0.0


@dataclass
class ControllerParams:
    scroll_trigger: float = 0.62     # scroll once the reading line passes 62% of the view height
    scroll_target: float = 0.33      # ...and bring it back up to 33%
    cooldown_s: float = 0.9          # minimum time between automatic actions
    lost_face_s: float = 0.5         # face missing this long -> "Can't see you"
    waiting_s: float = 0.8           # not reading this long -> "Waiting"
    resume_s: float = 0.8            # reading this long after an interruption -> "Following"
    page_turn_progress: float = 0.65 # on the last line, this far along...
    page_turn_hold_s: float = 0.5    # ...for this long -> next page
    next_line_hidden: float = 0.92   # next line counts as hidden below this fraction of the view
    near_line_end: float = 0.6       # progress along the current line that counts as "nearly done"


@dataclass(frozen=True)
class Frame:
    """What the controller sees each update."""

    t: float
    face_present: bool
    tracker: TrackerOutput
    line_view_y: float | None    # current line's centre in viewport pixels (from the top)
    line_page: int | None        # page of the current line
    line_is_last_on_page: bool
    shown_page: int              # page currently shown (page mode)
    viewport_h: float
    mode: Mode
    next_line_view_y: float | None = None   # next line's centre in viewport pixels


class Controller:
    def __init__(self, params: ControllerParams | None = None):
        self.p = params or ControllerParams()
        self.status = Status.WAITING
        self._face_missing_since: float | None = None
        self._not_reading_since: float | None = None
        self._reading_since: float | None = None
        self._last_action_t = -1e9
        self._end_of_page_since: float | None = None

    def notify_manual_action(self, t: float) -> None:
        """User scrolled/turned by hand: hold off automatic actions briefly."""
        self._last_action_t = t

    def update(self, f: Frame) -> tuple[Status, list[Action]]:
        p = self.p
        if f.mode is Mode.PAUSED:
            self.status = Status.PAUSED
            self._reading_since = None
            return self.status, []

        # Face present?
        if not f.face_present:
            self._face_missing_since = self._face_missing_since or f.t
            self._reading_since = None
            if f.t - self._face_missing_since >= p.lost_face_s:
                self.status = Status.NO_FACE
            elif self.status is Status.FOLLOWING:
                self.status = Status.WAITING
            return self.status, []
        self._face_missing_since = None

        # Reading?
        reading = f.tracker.reading and f.tracker.line_id is not None
        if not reading:
            self._not_reading_since = self._not_reading_since or f.t
            self._reading_since = None
            self._end_of_page_since = None
            if f.t - self._not_reading_since >= p.waiting_s or self.status is not Status.FOLLOWING:
                self.status = Status.WAITING
            return self.status, []
        self._not_reading_since = None
        self._reading_since = self._reading_since or f.t

        if self.status is not Status.FOLLOWING:
            if f.t - self._reading_since < p.resume_s:
                return self.status, []
            self.status = Status.FOLLOWING

        # Following: decide on actions.
        if f.t - self._last_action_t < p.cooldown_s:
            return self.status, []
        actions: list[Action] = []
        if f.mode is Mode.SCROLL and f.line_view_y is not None:
            if f.line_view_y > p.scroll_trigger * f.viewport_h:
                actions.append(Action("scroll_by", f.line_view_y - p.scroll_target * f.viewport_h))
            elif (f.next_line_view_y is not None
                  and f.next_line_view_y > p.next_line_hidden * f.viewport_h
                  and f.tracker.progress >= p.near_line_end):
                # The next line is out of view (e.g. a big gap before the next page):
                # bring it in as the reader nears the end of the current line.
                actions.append(Action("scroll_by", f.next_line_view_y - p.scroll_target * f.viewport_h))
        elif f.mode is Mode.PAGE:
            if f.line_page is not None and f.line_page > f.shown_page:
                actions.append(Action("next_page"))   # a sweep already moved us onto the next page
            elif f.line_is_last_on_page and f.tracker.progress >= p.page_turn_progress:
                self._end_of_page_since = self._end_of_page_since or f.t
                if f.t - self._end_of_page_since >= p.page_turn_hold_s:
                    actions.append(Action("next_page"))
            else:
                self._end_of_page_since = None

        if actions:
            self._last_action_t = f.t
            self._end_of_page_since = None
        return self.status, actions
