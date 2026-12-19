"""Synthetic reading traces: noisy gaze that reads lines left to right with return sweeps.

Used by the tests and for tuning the tracker without a camera.
"""
from __future__ import annotations

import numpy as np

from .pdf_layout import LayoutLine


def make_lines(n: int = 40, x0: float = 100, x1: float = 900, top: float = 50,
               height: float = 20, spacing: float = 28, page_size: int | None = None) -> list[LayoutLine]:
    lines = []
    for i in range(n):
        page = i // page_size if page_size else 0
        y0 = top + i * spacing + (page * 2 * spacing if page_size else 0)
        last = (page_size is not None and (i + 1) % page_size == 0) or i == n - 1
        lines.append(LayoutLine(i, page, x0, y0, x1, y0 + height, last))
    return lines


def read_lines(lines: list[LayoutLine], start: int, count: int, t0: float = 0.0, fps: float = 30.0,
               noise_x: float = 25.0, noise_y: float = 28.0, fixations_per_line: int = 6,
               fixation_s: float = 0.25, bias_y: float = 0.0, seed: int = 0):
    """Yield (t, (x, y), true_line_id) for reading `count` lines starting at `start`."""
    rng = np.random.default_rng(seed)
    dt = 1.0 / fps
    t = t0
    for lid in range(start, start + count):
        ln = lines[lid]
        xs = np.linspace(ln.x0 + 0.05 * ln.width, ln.x1 - 0.05 * ln.width, fixations_per_line)
        for fx in xs:
            for _ in range(int(fixation_s * fps)):
                yield t, (fx + rng.normal(0, noise_x), ln.cy + bias_y + rng.normal(0, noise_y)), lid
                t += dt


def stare(x: float, y: float, seconds: float, t0: float, fps: float = 30.0, noise: float = 20.0, seed: int = 1):
    rng = np.random.default_rng(seed)
    t = t0
    for _ in range(int(seconds * fps)):
        yield t, (x + rng.normal(0, noise), y + rng.normal(0, noise))
        t += 1.0 / fps
