# Fake readers: noisy gaze that reads lines left to right with return sweeps.
# Used by the tests and for tuning without a camera.
import numpy as np

from .pdf_layout import LayoutLine


def mkLines(n = 40, x0 = 100, x1 = 900, top = 50, height = 20, spacing = 28, perPage = None):
    lines = []
    for i in range(n):
        page = i // perPage if perPage else 0
        y0 = top + i * spacing + (page * 2 * spacing if perPage else 0)
        last = (perPage is not None and (i + 1) % perPage == 0) or i == n - 1
        lines.append(LayoutLine(i, page, x0, y0, x1, y0 + height, last))
    return lines


def readSim(lines, start, count, t0 = 0.0, fps = 30.0, nx = 25.0, ny = 28.0, bx = 0.0,
            fixN = 6, fixS = 0.25, bias = 0.0, seed = 0):
    # yields (t, (x, y), trueLineId)
    rng = np.random.default_rng(seed)
    t = t0
    for lid in range(start, start + count):
        ln = lines[lid]
        for fx in np.linspace(ln.x0 + 0.05 * ln.width, ln.x1 - 0.05 * ln.width, fixN):
            for _ in range(int(fixS * fps)):
                yield t, (fx + bx + rng.normal(0, nx), ln.cy + bias + rng.normal(0, ny)), lid
                t += 1.0 / fps


def stare(x, y, seconds, t0, fps = 30.0, noise = 20.0, seed = 1):
    rng = np.random.default_rng(seed)
    t = t0
    for _ in range(int(seconds * fps)):
        yield t, (x + rng.normal(0, noise), y + rng.normal(0, noise))
        t += 1.0 / fps
