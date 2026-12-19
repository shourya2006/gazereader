"""Where GazeReader keeps its files, and fetching the face-landmark model."""
from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

APP_DIR = Path.home() / "Library" / "Application Support" / "GazeReader"
CALIBRATION_PATH = APP_DIR / "calibration.json"
MODEL_PATH = APP_DIR / "models" / "face_landmarker.task"
SESSIONS_DIR = APP_DIR / "sessions"

# Google's official MediaPipe Face Landmarker model (Apache-2.0).
MODEL_URLS = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task",
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
)


def ensure_model() -> Path:
    """Download the face model on first run (about 3.6 MB). Returns its path."""
    if MODEL_PATH.exists() and MODEL_PATH.stat().st_size > 100_000:
        return MODEL_PATH
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = MODEL_PATH.with_suffix(".part")
    last_err: Exception | None = None
    for url in MODEL_URLS:
        try:
            print(f"Downloading face model (first run only) from {url} ...", file=sys.stderr)
            urllib.request.urlretrieve(url, tmp)
            tmp.rename(MODEL_PATH)
            return MODEL_PATH
        except OSError as e:
            last_err = e
    raise RuntimeError(f"Could not download the face model: {last_err}")
