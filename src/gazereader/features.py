# Turns MediaPipe face landmarks into a small feature vector for gaze.
# Iris position is measured inside the eye opening, in eye widths, so it
# doesn't change when you move closer to or further from the camera.
from collections import deque

import numpy as np

# MediaPipe Face Landmarker indices (478 points with iris). Right/left = the person's own eyes.
RIGHT_EYE = {'outer': 33, 'inner': 133, 'top': 159, 'bottom': 145}
LEFT_EYE = {'outer': 263, 'inner': 362, 'top': 386, 'bottom': 374}
RIGHT_IRIS = (469, 470, 471, 472)
LEFT_IRIS = (474, 475, 476, 477)
NOSE_TIP = 1
NUM_LANDMARKS = 478

FEATURE_NAMES = ('eyeU', 'eyeV', 'noseX', 'noseY', 'faceX', 'faceY', 'faceScale', 'openness')
NUM_FEATURES = len(FEATURE_NAMES)


class FaceFeatures:
    def __init__(self, t, face, vector = None, openness = 0.0, blink = False, brightness = 0.0):
        self.t = t
        self.face = face
        self.vector = vector
        self.openness = openness
        self.blink = blink
        self.brightness = brightness

    @property
    def valid(self):
        return self.face and self.vector is not None and not self.blink


def toPx(landmarks, w, h):
    return np.array([[lm.x * w, lm.y * h] for lm in landmarks], dtype = np.float64)


def getFeats(pts, w, h):
    if pts.shape[0] < NUM_LANDMARKS:
        raise ValueError('iris landmarks missing')

    def measure(eye, iris):
        outer, inner = pts[eye['outer']], pts[eye['inner']]
        axis = inner - outer
        width = float(np.linalg.norm(axis))
        if width < 1e-6:
            raise ValueError('degenerate eye')

        ex = axis / width
        if ex[0] < 0:   # always measure u towards image-right, for both eyes
            ex = -ex
        ey = np.array([-ex[1], ex[0]])
        if ey[1] < 0:   # and v towards image-down
            ey = -ey

        mid = (outer + inner) / 2
        d = iris - mid
        gap = float(np.linalg.norm(pts[eye['top']] - pts[eye['bottom']]))
        return float(d @ ex) / width, float(d @ ey) / width, gap / width, mid


    iA = pts[list(RIGHT_IRIS)].mean(axis = 0)
    iB = pts[list(LEFT_IRIS)].mean(axis = 0)
    rm = (pts[RIGHT_EYE['outer']] + pts[RIGHT_EYE['inner']]) / 2
    lm = (pts[LEFT_EYE['outer']] + pts[LEFT_EYE['inner']]) / 2

    # pair each iris with the eye it's closest to
    same = np.linalg.norm(iA - rm) + np.linalg.norm(iB - lm)
    swapped = np.linalg.norm(iA - lm) + np.linalg.norm(iB - rm)
    if same > swapped:
        iA, iB = iB, iA

    rU, rV, rOpen, rMid = measure(RIGHT_EYE, iA)
    lU, lV, lOpen, lMid = measure(LEFT_EYE, iB)

    em = (rMid + lMid) / 2
    iod = float(np.linalg.norm(rMid - lMid))
    nose = pts[NOSE_TIP]
    openness = (rOpen + lOpen) / 2

    vec = np.array([
        (rU + lU) / 2,
        (rV + lV) / 2,
        (nose[0] - em[0]) / iod,   # head turn
        (nose[1] - em[1]) / iod,   # head tilt
        em[0] / w - 0.5,           # where the face is in the frame
        em[1] / h - 0.5,
        iod / w,                   # distance to camera
        openness,                  # eyelids drop when looking down
    ])
    return vec, openness


class BlinkDetector:
    def __init__(self, ratio = 0.6, history = 90):
        self.ratio = ratio
        self.hist = deque(maxlen = history)

    def update(self, openness):
        baseline = float(np.median(self.hist)) if len(self.hist) >= 10 else None
        closed = baseline is not None and openness < self.ratio * baseline
        if not closed:
            self.hist.append(openness)
        return closed
