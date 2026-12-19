# One-Euro filter (Casiez et al., CHI 2012): smooths a lot when the gaze is still,
# and only a little when it moves fast, so real jumps aren't delayed.
import math


def alpha(cutoff, dt):
    tau = 1.0 / (2 * math.pi * cutoff)
    return 1.0 / (1.0 + tau / dt)


class LowPass:
    def __init__(self):
        self.value = None

    def __call__(self, x, alpha):
        self.value = x if self.value is None else alpha * x + (1 - alpha) * self.value
        return self.value


class OneEuroFilter:
    def __init__(self, minCut = 1.0, beta = 0.01, dCut = 1.0):
        self.minCut = minCut
        self.beta = beta
        self.dCut = dCut
        self.reset()

    def reset(self):
        self.x = LowPass()
        self.dx = LowPass()
        self.prevT = None

    def __call__(self, t, x):
        if self.prevT is None or t <= self.prevT:
            self.prevT = t
            self.dx.value = 0.0
            return self.x(x, 1.0)

        dt = t - self.prevT
        self.prevT = t
        speed = self.dx((x - self.x.value) / dt, alpha(self.dCut, dt))
        cutoff = self.minCut + self.beta * abs(speed)
        return self.x(x, alpha(cutoff, dt))


class PointFilter:
    def __init__(self, minCut = 0.8, beta = 0.004):
        self.fx = OneEuroFilter(minCut, beta)
        self.fy = OneEuroFilter(minCut, beta)

    def reset(self):
        self.fx.reset()
        self.fy.reset()

    def __call__(self, t, x, y):
        return self.fx(t, x), self.fy(t, y)
