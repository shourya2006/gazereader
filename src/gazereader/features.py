"""Turn MediaPipe face landmarks into a small, stable feature vector for gaze.

Pure functions only (no camera, no Qt), so everything here is unit-testable.

The idea: where the iris sits inside the eye opening tells us where the person
is looking. We measure the iris position relative to the two eye corners, in
units of eye width, so the numbers don't change when the person moves closer to
or further from the camera. Head position and orientation are added so the
calibration can partly compensate for small head movements.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

# MediaPipe Face Landmarker indices (478 points when iris landmarks are included).
# "Right"/"left" are the subject's own eyes.
RIGHT_EYE = {"outer": 33, "inner": 133, "top": 159, "bottom": 145}
LEFT_EYE = {"outer": 263, "inner": 362, "top": 386, "bottom": 374}
RIGHT_IRIS = (469, 470, 471, 472)
LEFT_IRIS = (474, 475, 476, 477)
NOSE_TIP = 1
NUM_LANDMARKS_WITH_IRIS = 478

FEATURE_NAMES = ("eye_u", "eye_v", "nose_x", "nose_y", "face_x", "face_y", "face_scale")


@dataclass(frozen=True)
class EyeMeasure:
    u: float          # horizontal iris offset (image +x direction), in eye widths
    v: float          # vertical iris offset (image +y = down), in eye widths
    openness: float   # eyelid gap / eye width
    center: np.ndarray
    width: float


@dataclass(frozen=True)
class FaceFeatures:
    """Everything the app needs from one camera frame."""

    t: float                       # seconds (monotonic clock)
    face_present: bool
    vector: np.ndarray | None      # FEATURE_NAMES order; None if no face
    openness: float = 0.0          # mean eye openness
    blink: bool = False            # eyes currently closed -> gaze unreliable
    brightness: float = 0.0        # mean frame brightness 0..255 (for setup tips)

    @property
    def gaze_valid(self) -> bool:
        return self.face_present and self.vector is not None and not self.blink


def _measure_eye(pts: np.ndarray, eye: dict[str, int], iris_center: np.ndarray) -> EyeMeasure:
    outer, inner = pts[eye["outer"]], pts[eye["inner"]]
    axis = inner - outer
    width = float(np.linalg.norm(axis))
    if width < 1e-6:
        raise ValueError("degenerate eye")
    ex = axis / width
    if ex[0] < 0:  # always measure "u" towards image-right, for both eyes
        ex = -ex
    ey = np.array([-ex[1], ex[0]])
    if ey[1] < 0:  # always measure "v" towards image-down
        ey = -ey
    mid = (outer + inner) / 2.0
    d = iris_center - mid
    gap = float(np.linalg.norm(pts[eye["top"]] - pts[eye["bottom"]]))
    return EyeMeasure(
        u=float(d @ ex) / width,
        v=float(d @ ey) / width,
        openness=gap / width,
        center=mid,
        width=width,
    )


def landmarks_to_pixels(landmarks, frame_w: int, frame_h: int) -> np.ndarray:
    """MediaPipe normalized landmarks -> (N, 2) array in pixels (keeps aspect ratio)."""
    return np.array([[lm.x * frame_w, lm.y * frame_h] for lm in landmarks], dtype=np.float64)


def compute_features(pts: np.ndarray, frame_w: int, frame_h: int) -> tuple[np.ndarray, float]:
    """(N>=478, 2) pixel landmarks -> (feature vector, mean eye openness)."""
    if pts.shape[0] < NUM_LANDMARKS_WITH_IRIS:
        raise ValueError("iris landmarks missing")
    iris_a = pts[list(RIGHT_IRIS)].mean(axis=0)
    iris_b = pts[list(LEFT_IRIS)].mean(axis=0)
    right_mid = (pts[RIGHT_EYE["outer"]] + pts[RIGHT_EYE["inner"]]) / 2
    left_mid = (pts[LEFT_EYE["outer"]] + pts[LEFT_EYE["inner"]]) / 2
    # Pair each iris with the eye it is closest to (robust to index conventions).
    if np.linalg.norm(iris_a - right_mid) + np.linalg.norm(iris_b - left_mid) > \
       np.linalg.norm(iris_a - left_mid) + np.linalg.norm(iris_b - right_mid):
        iris_a, iris_b = iris_b, iris_a
    r = _measure_eye(pts, RIGHT_EYE, iris_a)
    l = _measure_eye(pts, LEFT_EYE, iris_b)

    eyes_mid = (r.center + l.center) / 2
    interocular = float(np.linalg.norm(r.center - l.center))
    nose = pts[NOSE_TIP]
    vec = np.array([
        (r.u + l.u) / 2,
        (r.v + l.v) / 2,
        (nose[0] - eyes_mid[0]) / interocular,   # head turn (yaw) proxy
        (nose[1] - eyes_mid[1]) / interocular,   # head tilt (pitch) proxy
        eyes_mid[0] / frame_w - 0.5,             # where the face is in the frame
        eyes_mid[1] / frame_h - 0.5,
        interocular / frame_w,                   # distance-to-camera proxy
    ])
    return vec, (r.openness + l.openness) / 2


class BlinkDetector:
    """Flags frames where the eyes are closed, relative to this person's normal openness."""

    def __init__(self, ratio: float = 0.6, history: int = 90):
        self.ratio = ratio
        self._hist: deque[float] = deque(maxlen=history)

    def update(self, openness: float) -> bool:
        baseline = float(np.median(self._hist)) if len(self._hist) >= 10 else None
        closed = baseline is not None and openness < self.ratio * baseline
        if not closed:
            self._hist.append(openness)
        return closed
