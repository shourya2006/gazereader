"""Optional session recording (numbers only, never video), and offline replay.

Recordings let us re-run the tracker and controller on real gaze data without a
camera: for tuning, for regression tests, and later as ML training data.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from .controller import Controller, Frame, Mode
from .pdf_layout import LayoutLine
from .tracker import ReadingTracker


class Recorder:
    def __init__(self, folder: Path):
        folder.mkdir(parents=True, exist_ok=True)
        self.path = folder / time.strftime("session-%Y%m%d-%H%M%S.jsonl")
        self._f = self.path.open("w")

    def layout(self, lines: list[LayoutLine], viewport_h: float) -> None:
        self._write({"type": "layout", "viewport_h": viewport_h,
                     "lines": [[l.id, l.page, l.x0, l.y0, l.x1, l.y1, l.last_on_page] for l in lines]})

    def sample(self, **fields) -> None:
        self._write({"type": "sample", **fields})

    def _write(self, rec: dict) -> None:
        self._f.write(json.dumps(rec, separators=(",", ":")) + "\n")

    def close(self) -> None:
        self._f.close()


def replay(path: Path, verbose: bool = False) -> dict:
    """Re-run tracker + controller over a recording; returns a summary."""
    tracker, controller = ReadingTracker(), Controller()
    lines: list[LayoutLine] = []
    vh = 800.0
    counts = {"samples": 0, "sweep": 0, "resync": 0, "init": 0, "scroll_by": 0, "next_page": 0}
    for raw in path.open():
        rec = json.loads(raw)
        if rec["type"] == "layout":
            lines = [LayoutLine(*l) for l in rec["lines"]]
            vh = rec["viewport_h"]
            tracker.set_lines(lines)
            continue
        counts["samples"] += 1
        t = rec["t"]
        gaze = tuple(rec["layout"]) if rec.get("layout") else None
        out = tracker.update(t, gaze)
        if out.event:
            counts[out.event] += 1
        ln = lines[out.line_id] if out.line_id is not None else None
        mode = Mode(rec.get("mode", "scroll"))
        nxt = lines[ln.id + 1] if ln is not None and ln.id + 1 < len(lines) else None
        frame = Frame(t, rec["face"], out, (ln.cy - rec["scroll"]) if ln else None,
                      ln.page if ln else None, bool(ln and ln.last_on_page), rec.get("shown_page", 0), vh, mode,
                      (nxt.cy - rec["scroll"]) if nxt else None)
        status, actions = controller.update(frame)
        for a in actions:
            counts[a.kind] += 1
            if a.kind == "scroll_by":
                tracker.suppress(t + 0.6)
        if verbose and (out.event or actions):
            print(f"{t:9.2f}s line={out.line_id} event={out.event} status={status.value} actions={actions}")
    return counts


def replay_main() -> None:
    ap = argparse.ArgumentParser(description="Replay a GazeReader session recording.")
    ap.add_argument("recording", type=Path)
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()
    print(replay(args.recording, args.verbose))
