# Camera + face landmarks on a background thread.
# Frames are analysed and thrown away straight away; only the feature numbers leave this thread.
import contextlib
import os
import time

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.core.base_options import BaseOptions
from PySide6.QtCore import QThread, Signal
from PySide6.QtGui import QImage

from .features import LEFT_IRIS, RIGHT_IRIS, BlinkDetector, FaceFeatures, getFeats, toPx

CAMERA_HELP = (
    "GazeReader can't open the camera.\n\n"
    'Check System Settings > Privacy & Security > Camera and allow the app you '
    'launched GazeReader from (for example Terminal), then start it again.'
)


@contextlib.contextmanager
def quiet():
    # MediaPipe prints INFO lines from C++ when the model loads/unloads; mute fd 2 for those calls
    saved = os.dup(2)
    devnull = os.open(os.devnull, os.O_WRONLY)
    try:
        os.dup2(devnull, 2)
        yield
    finally:
        os.dup2(saved, 2)
        os.close(saved)
        os.close(devnull)


def askCam(cam = 0):
    # open once on the main thread so macOS can show its permission prompt properly
    cap = cv2.VideoCapture(cam, cv2.CAP_AVFOUNDATION)
    ok = cap.isOpened()
    cap.release()
    return ok


def thumb(rgb, pts):
    img = rgb.copy()
    if pts is not None:
        for idx in (*RIGHT_IRIS, *LEFT_IRIS):
            cv2.circle(img, (int(pts[idx][0]), int(pts[idx][1])), 3, (14, 159, 142), -1)
    img = cv2.flip(img, 1)   # mirror, like a selfie camera
    h, w = img.shape[:2]
    img = np.ascontiguousarray(cv2.resize(img, (480, int(h * 480 / w))))
    return QImage(img.data, img.shape[1], img.shape[0], img.shape[1] * 3, QImage.Format.Format_RGB888).copy()


class CameraWorker(QThread):
    featsReady = Signal(object)   # FaceFeatures
    frameReady = Signal(QImage)    # only while showFrame
    failed = Signal(str)

    def __init__(self, model, cam = 0, parent = None):
        super().__init__(parent)
        self.model = model
        self.cam = cam
        self.showFrame = False
        self.running = False

    def stop(self):
        self.running = False
        self.wait(2000)

    def openCam(self, waitS = 30.0):
        # the first try fails while macOS's permission prompt is up, so keep trying
        deadline = time.monotonic() + waitS
        while self.running and time.monotonic() < deadline:
            cap = cv2.VideoCapture(self.cam, cv2.CAP_AVFOUNDATION)
            if cap.isOpened():
                return cap
            cap.release()
            time.sleep(1.0)
        return None

    def run(self):
        self.running = True
        cap = self.openCam()
        if cap is None:
            if self.running:
                self.failed.emit(CAMERA_HELP)
            return

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        options = vision.FaceLandmarkerOptions(
            base_options = BaseOptions(model_asset_path = str(self.model)),
            running_mode = vision.RunningMode.VIDEO,
            num_faces = 1,
        )
        with quiet():
            landmarker = vision.FaceLandmarker.create_from_options(options)

        blink = BlinkDetector()
        t0 = time.monotonic()
        lastTs = -1
        bad = 0
        try:
            while self.running:
                ok, frame = cap.read()
                if not ok:
                    bad += 1
                    if bad > 60:
                        self.failed.emit(CAMERA_HELP)
                        return
                    continue
                bad = 0

                t = time.monotonic()
                ts = max(int((t - t0) * 1000), lastTs + 1)   # MediaPipe wants increasing timestamps
                lastTs = ts
                h, w = frame.shape[:2]
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                res = landmarker.detect_for_video(mp.Image(image_format = mp.ImageFormat.SRGB, data = rgb), ts)
                brightness = float(cv2.cvtColor(cv2.resize(frame, (64, 36)), cv2.COLOR_BGR2GRAY).mean())

                pts = None
                feats = FaceFeatures(t, False, brightness = brightness)
                if res.face_landmarks:
                    pts = toPx(res.face_landmarks[0], w, h)
                    try:
                        vec, openness = getFeats(pts, w, h)
                        feats = FaceFeatures(t, True, vec, openness, blink.update(openness), brightness)
                    except ValueError:
                        pass
                self.featsReady.emit(feats)

                if self.showFrame:
                    self.frameReady.emit(thumb(rgb, pts))
        finally:
            cap.release()
            with quiet():
                landmarker.close()
