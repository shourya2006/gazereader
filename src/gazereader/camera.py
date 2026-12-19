"""Camera + face landmarks on a background thread.

Frames are analysed and thrown away immediately: nothing is saved. Only the
small feature vector (a handful of numbers) leaves this thread.
"""
from __future__ import annotations

import time
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.core.base_options import BaseOptions
from PySide6.QtCore import QThread, Signal
from PySide6.QtGui import QImage

from .features import (LEFT_IRIS, RIGHT_IRIS, BlinkDetector, FaceFeatures, compute_features,
                       landmarks_to_pixels)

CAMERA_HELP = (
    "GazeReader can't open the camera.\n\n"
    "Check System Settings > Privacy & Security > Camera and allow the app you "
    "launched GazeReader from (for example Terminal), then start it again."
)


class CameraWorker(QThread):
    features_ready = Signal(object)   # FaceFeatures
    preview_ready = Signal(QImage)    # mirrored preview, only while preview_enabled
    failed = Signal(str)

    def __init__(self, model_path: Path, camera_index: int = 0, parent=None):
        super().__init__(parent)
        self.model_path = model_path
        self.camera_index = camera_index
        self.preview_enabled = False
        self._running = False

    def stop(self) -> None:
        self._running = False
        self.wait(2000)

    def run(self) -> None:
        self._running = True
        cap = cv2.VideoCapture(self.camera_index, cv2.CAP_AVFOUNDATION)
        if not cap.isOpened():
            self.failed.emit(CAMERA_HELP)
            return
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        options = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(self.model_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=1,
        )
        landmarker = vision.FaceLandmarker.create_from_options(options)
        blink = BlinkDetector()
        t0, last_ts, bad_reads = time.monotonic(), -1, 0
        try:
            while self._running:
                ok, frame = cap.read()
                if not ok:
                    bad_reads += 1
                    if bad_reads > 60:
                        self.failed.emit(CAMERA_HELP)
                        return
                    continue
                bad_reads = 0
                t = time.monotonic()
                ts = max(int((t - t0) * 1000), last_ts + 1)   # MediaPipe needs increasing timestamps
                last_ts = ts
                h, w = frame.shape[:2]
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                result = landmarker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts)
                brightness = float(cv2.cvtColor(cv2.resize(frame, (64, 36)), cv2.COLOR_BGR2GRAY).mean())

                pts = None
                if result.face_landmarks:
                    pts = landmarks_to_pixels(result.face_landmarks[0], w, h)
                    try:
                        vec, openness = compute_features(pts, w, h)
                        feats = FaceFeatures(t, True, vec, openness, blink.update(openness), brightness)
                    except ValueError:
                        feats = FaceFeatures(t, False, None, brightness=brightness)
                else:
                    feats = FaceFeatures(t, False, None, brightness=brightness)
                self.features_ready.emit(feats)

                if self.preview_enabled:
                    self.preview_ready.emit(_preview(rgb, pts))
        finally:
            cap.release()
            landmarker.close()


def _preview(rgb: np.ndarray, pts: np.ndarray | None) -> QImage:
    img = rgb.copy()
    if pts is not None:
        for idx in (*RIGHT_IRIS, *LEFT_IRIS):
            cv2.circle(img, (int(pts[idx][0]), int(pts[idx][1])), 3, (14, 159, 142), -1)
    img = cv2.flip(img, 1)                       # mirror, like a selfie camera
    h, w = img.shape[:2]
    scale = 480 / w
    img = np.ascontiguousarray(cv2.resize(img, (480, int(h * scale))))
    return QImage(img.data, img.shape[1], img.shape[0], img.shape[1] * 3, QImage.Format.Format_RGB888).copy()
