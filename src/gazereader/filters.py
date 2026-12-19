"""Smoothing for the gaze signal.

The One-Euro filter (Casiez et al., CHI 2012) smooths heavily when the signal is
nearly still (removes jitter while you read one spot) and lightly when it moves
fast (so a deliberate jump of the eyes is not delayed much).
"""
from __future__ import annotations

import math


class _LowPass:
    def __init__(self):
        self.value: float | None = None

    def __call__(self, x: float, alpha: float) -> float:
        self.value = x if self.value is None else alpha * x + (1 - alpha) * self.value
        return self.value


def _alpha(cutoff_hz: float, dt: float) -> float:
    tau = 1.0 / (2 * math.pi * cutoff_hz)
    return 1.0 / (1.0 + tau / dt)


class OneEuroFilter:
    def __init__(self, min_cutoff: float = 1.0, beta: float = 0.01, d_cutoff: float = 1.0):
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self._x, self._dx = _LowPass(), _LowPass()
        self._t: float | None = None

    def reset(self) -> None:
        self._x, self._dx, self._t = _LowPass(), _LowPass(), None

    def __call__(self, t: float, x: float) -> float:
        if self._t is None or t <= self._t:
            self._t = t
            self._dx.value = 0.0
            return self._x(x, 1.0)
        dt = t - self._t
        self._t = t
        prev = self._x.value
        dx = self._dx((x - prev) / dt, _alpha(self.d_cutoff, dt))
        cutoff = self.min_cutoff + self.beta * abs(dx)
        return self._x(x, _alpha(cutoff, dt))


class PointFilter:
    """One-Euro filter for a 2D point (screen pixels)."""

    def __init__(self, min_cutoff: float = 0.8, beta: float = 0.004):
        self.fx = OneEuroFilter(min_cutoff, beta)
        self.fy = OneEuroFilter(min_cutoff, beta)

    def reset(self) -> None:
        self.fx.reset()
        self.fy.reset()

    def __call__(self, t: float, x: float, y: float) -> tuple[float, float]:
        return self.fx(t, x), self.fy(t, y)
