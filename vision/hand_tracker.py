"""MediaPipe single-hand landmark detection."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np


class HandTracker:
    """Wrap classic MediaPipe Hands or the newer Tasks API."""

    def __init__(self, model_path: str | Path | None = None) -> None:
        try:
            import mediapipe as mp

            self._mp = mp
            if hasattr(mp, "solutions"):
                self._initialize_classic(mp)
            else:
                selected_model = (
                    Path(model_path) if model_path else self.default_model_path()
                )
                self._initialize_tasks(mp, selected_model)
        except Exception as exc:
            raise RuntimeError(f"No se pudo inicializar MediaPipe: {exc}") from exc

    @staticmethod
    def default_model_path() -> Path:
        """Return the bundled Tasks model location."""
        return Path(__file__).resolve().parents[1] / "assets" / "hand_landmarker.task"

    def _initialize_classic(self, mp: Any) -> None:
        self._backend = "classic"
        self._hands_module = mp.solutions.hands
        self._drawing = mp.solutions.drawing_utils
        self._hands = self._hands_module.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.55,
            min_tracking_confidence=0.55,
        )

    def _initialize_tasks(self, mp: Any, model_path: Path) -> None:
        if not model_path.is_file():
            raise FileNotFoundError(
                f"falta el modelo {model_path}. Consulta README.md para descargarlo"
            )
        self._backend = "tasks"
        vision = mp.tasks.vision
        options = vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=1,
            min_hand_detection_confidence=0.55,
            min_hand_presence_confidence=0.55,
            min_tracking_confidence=0.55,
        )
        self._hands = vision.HandLandmarker.create_from_options(options)
        self._connections = vision.HandLandmarksConnections.HAND_CONNECTIONS
        self._started_at = time.perf_counter()
        self._last_timestamp = -1

    def process(
        self, frame_bgr: np.ndarray
    ) -> tuple[np.ndarray, list[tuple[float, float, float]], bool]:
        """Return an annotated BGR frame, normalized landmarks, and status."""
        if self._backend == "classic":
            annotated, landmarks = self._process_classic(frame_bgr)
        else:
            annotated, landmarks = self._process_tasks(frame_bgr)
        return annotated, landmarks, bool(landmarks)

    def _process_classic(
        self, frame_bgr: np.ndarray
    ) -> tuple[np.ndarray, list[tuple[float, float, float]]]:
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        results: Any = self._hands.process(rgb)
        annotated = frame_bgr.copy()
        landmarks: list[tuple[float, float, float]] = []
        if results.multi_hand_landmarks:
            hand = results.multi_hand_landmarks[0]
            landmarks = [(point.x, point.y, point.z) for point in hand.landmark]
            self._drawing.draw_landmarks(
                annotated, hand, self._hands_module.HAND_CONNECTIONS
            )
        return annotated, landmarks

    def _process_tasks(
        self, frame_bgr: np.ndarray
    ) -> tuple[np.ndarray, list[tuple[float, float, float]]]:
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        timestamp = max(
            self._last_timestamp + 1,
            int((time.perf_counter() - self._started_at) * 1000),
        )
        self._last_timestamp = timestamp
        results = self._hands.detect_for_video(image, timestamp)
        annotated = frame_bgr.copy()
        landmarks: list[tuple[float, float, float]] = []
        if results.hand_landmarks:
            hand = results.hand_landmarks[0]
            landmarks = [(point.x, point.y, point.z) for point in hand]
            self._draw_tasks_landmarks(annotated, landmarks)
        return annotated, landmarks

    def _draw_tasks_landmarks(
        self, frame: np.ndarray, landmarks: list[tuple[float, float, float]]
    ) -> None:
        height, width = frame.shape[:2]
        points = [
            (int(np.clip(x, 0, 1) * (width - 1)), int(np.clip(y, 0, 1) * (height - 1)))
            for x, y, _z in landmarks
        ]
        for connection in self._connections:
            cv2.line(
                frame,
                points[connection.start],
                points[connection.end],
                (80, 210, 120),
                2,
                cv2.LINE_AA,
            )
        for point in points:
            cv2.circle(frame, point, 4, (70, 130, 255), -1, cv2.LINE_AA)

    def close(self) -> None:
        """Release MediaPipe resources."""
        self._hands.close()
