"""Non-blocking Qt camera capture worker."""

from __future__ import annotations

import time

import cv2
import numpy as np
from PySide6.QtCore import QObject, Signal, Slot
from PySide6.QtGui import QImage

from vision.gesture_classifier import GestureClassifier
from vision.hand_tracker import HandTracker


def mirror_camera_frame(frame: np.ndarray) -> np.ndarray:
    """Mirror a camera frame so display, landmarks, and handedness agree."""
    return cv2.flip(frame, 1)


def compensate_mirrored_camera_rotation(
    delta_x: float, delta_y: float
) -> tuple[float, float]:
    """Apply the desired camera response opposite to visible palm motion."""
    return -delta_x, -delta_y


class CameraWorker(QObject):
    """Capture frames and detect one hand from a worker thread."""

    frame_ready = Signal(QImage)
    hand_status_changed = Signal(bool)
    hands_ready = Signal(object)
    gesture_updated = Signal(str, float, float)
    fps_updated = Signal(float)
    error_occurred = Signal(str)
    finished = Signal()

    def __init__(self) -> None:
        super().__init__()
        self._running = False

    @Slot()
    def start(self) -> None:
        """Open camera zero and run capture until stop is requested."""
        self._running = True
        capture = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        if not capture.isOpened():
            capture.release()
            capture = cv2.VideoCapture(0)
        if not capture.isOpened():
            self.error_occurred.emit("No se pudo abrir la cámara 0.")
            self.finished.emit()
            return
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        capture.set(cv2.CAP_PROP_FPS, 30)
        tracker: HandTracker | None = None
        try:
            tracker = HandTracker()
            classifier = GestureClassifier()
            frame_count = 0
            fps_started = time.perf_counter()
            while self._running:
                ok, frame = capture.read()
                if not ok:
                    self.error_occurred.emit("No se pudo leer un frame de la cámara.")
                    break
                # MediaPipe handedness follows the selfie-camera convention. Process
                # and display the same mirrored frame so LEFT/RIGHT and cursor motion
                # match what the user sees instead of moving in opposite directions.
                frame = mirror_camera_frame(frame)
                annotated, hands, detected = tracker.process_hands(frame)
                self.hand_status_changed.emit(detected)
                self.hands_ready.emit(hands)
                landmarks = list(hands[0].landmarks) if hands else []
                command = classifier.update(landmarks)
                self.gesture_updated.emit(
                    command.name, command.delta_x, command.delta_y
                )
                rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
                height, width, channels = rgb.shape
                image = QImage(
                    rgb.data,
                    width,
                    height,
                    channels * width,
                    QImage.Format.Format_RGB888,
                ).copy()
                self.frame_ready.emit(image)
                frame_count += 1
                elapsed = time.perf_counter() - fps_started
                if elapsed >= 0.75:
                    self.fps_updated.emit(frame_count / elapsed)
                    frame_count = 0
                    fps_started = time.perf_counter()
        except Exception as exc:
            self.error_occurred.emit(f"Fallo en cámara/MediaPipe: {exc}")
        finally:
            self._running = False
            capture.release()
            if tracker is not None:
                tracker.close()
            self.finished.emit()

    @Slot()
    def stop(self) -> None:
        """Request capture shutdown."""
        self._running = False
