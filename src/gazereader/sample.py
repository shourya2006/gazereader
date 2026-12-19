"""Generate a comfortable multi-page sample PDF for trying GazeReader."""
from __future__ import annotations

from pathlib import Path

import pymupdf

PARAGRAPHS = [
    "When you read, your eyes do not glide smoothly along a line. They hop. Each hop lands "
    "for a fraction of a second, takes in a few words, and then jumps a little further to the "
    "right. At the end of the line comes one long jump back to the left, to the start of the "
    "next line. That long jump is called a return sweep, and it is the heartbeat GazeReader listens for.",
    "A laptop camera cannot tell exactly which word you are looking at. It can, however, tell "
    "roughly where your eyes are pointing, and it can see those long sweeps very clearly. By "
    "counting sweeps and checking them against where the lines of text actually are on the "
    "page, the app keeps track of the line you are on, even when its estimate wobbles.",
    "Try reading this page normally. Do not stare at the highlight or try to help it. Just read "
    "at your usual pace. When you reach the lower part of the window, the text should move up "
    "gently on its own, so that the line you are reading returns to a comfortable height.",
    "Now try a few experiments. Look away from the screen for a couple of seconds and watch the "
    "status light change to Waiting. Glance at the bottom of the page and then come back: nothing "
    "should move, because a quick glance is not reading. Go back up to re-read an earlier "
    "paragraph, and the app should follow you there instead of pushing the page forward.",
    "If the page moves at the wrong moment, press U to undo. If following feels poor overall, "
    "press C to calibrate again. Better light on your face, and sitting at a normal reading "
    "distance with the camera roughly at eye level, both make a large difference.",
    "The rest of this document is here simply to give you more pages to read. Each paragraph "
    "repeats the same ideas in slightly different words, so you can keep reading for as long as "
    "you like while you get a feel for how the app behaves.",
]


def make_sample_pdf(path: Path, pages: int = 6) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open()
    for n in range(pages):
        page = doc.new_page(width=595, height=842)   # A4
        page.insert_text((72, 90), f"GazeReader sample · page {n + 1}", fontsize=20)
        rect = pymupdf.Rect(72, 120, 523, 790)
        text = "\n\n".join(PARAGRAPHS[(n + i) % len(PARAGRAPHS)] for i in range(4))
        page.insert_textbox(rect, text, fontsize=13, lineheight=1.55)
    doc.save(path)
    return path
