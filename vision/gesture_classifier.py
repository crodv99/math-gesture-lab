"""Stateful classification of simple hand gestures."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class GestureCommand:
    """A classified gesture and its normalized motion values."""

    name: str
    delta_x: float = 0.0
    delta_y: float = 0.0


class GestureClassifier:
    """Recognize rotation, zoom, and reset commands from 21 landmarks."""

    ROTATE = "rotate"
    ZOOM = "zoom"
    RESET = "reset"
    FIST = "fist"
    NONE = "none"

    def __init__(
        self, smoothing: float = 0.42, reset_hold_seconds: float = 1.0
    ) -> None:
        self._smoothing = smoothing
        self._reset_hold_seconds = reset_hold_seconds
        self._smoothed: np.ndarray | None = None
        self._active_gesture = self.NONE
        self._last_palm_center: np.ndarray | None = None
        self._last_pinch_ratio: float | None = None
        self._fist_started_at: float | None = None
        self._reset_latched = False

    def update(
        self,
        landmarks: list[tuple[float, float, float]],
        timestamp: float | None = None,
    ) -> GestureCommand:
        """Classify landmarks and return incremental control motion."""
        if len(landmarks) != 21:
            self.reset()
            return GestureCommand(self.NONE)

        now = time.monotonic() if timestamp is None else timestamp
        points = np.asarray(landmarks, dtype=np.float64)
        if self._smoothed is None:
            self._smoothed = points
        else:
            alpha = self._smoothing
            self._smoothed = alpha * points + (1.0 - alpha) * self._smoothed

        points = self._smoothed
        palm_scale = max(
            float(np.linalg.norm(points[9, :2] - points[0, :2])),
            float(np.linalg.norm(points[5, :2] - points[17, :2])),
            1e-6,
        )
        extended = self._extended_fingers(points)
        pinch_ratio = float(np.linalg.norm(points[4, :2] - points[8, :2])) / palm_scale
        three_finger_distances = (
            np.linalg.norm(points[4, :2] - points[8, :2]),
            np.linalg.norm(points[4, :2] - points[12, :2]),
            np.linalg.norm(points[8, :2] - points[12, :2]),
        )
        three_finger_grab = max(three_finger_distances) / palm_scale <= 0.50

        closed_fist = extended == [False, False, False, False, False]
        if closed_fist:
            return self._reset_pose_command(now)
        if three_finger_grab:
            self._transition_to(self.NONE)
            return GestureCommand(self.NONE)
        if pinch_ratio < 0.55 and sum(extended[1:]) >= 2:
            return self._zoom_command(pinch_ratio)
        if sum(extended) >= 4:
            palm_center = np.mean(points[[0, 5, 9, 13, 17], :2], axis=0)
            return self._rotation_command(palm_center)
        self._transition_to(self.NONE)
        return GestureCommand(self.NONE)

    @staticmethod
    def _extended_fingers(points: np.ndarray) -> list[bool]:
        wrist = points[0, :2]
        # Thumb uses its MCP as reference; the other fingers use wrist distance.
        thumb = np.linalg.norm(points[4, :2] - points[2, :2]) > (
            np.linalg.norm(points[3, :2] - points[2, :2]) * 1.35
        )
        fingers = [thumb]
        for tip, pip in ((8, 6), (12, 10), (16, 14), (20, 18)):
            tip_distance = np.linalg.norm(points[tip, :2] - wrist)
            pip_distance = np.linalg.norm(points[pip, :2] - wrist)
            fingers.append(bool(tip_distance > pip_distance * 1.12))
        return fingers

    def _rotation_command(self, palm_center: np.ndarray) -> GestureCommand:
        if self._active_gesture != self.ROTATE or self._last_palm_center is None:
            self._transition_to(self.ROTATE)
            self._last_palm_center = palm_center
            return GestureCommand(self.ROTATE)
        delta = palm_center - self._last_palm_center
        self._last_palm_center = palm_center
        return GestureCommand(
            self.ROTATE,
            float(np.clip(delta[0], -0.08, 0.08)),
            float(np.clip(delta[1], -0.08, 0.08)),
        )

    def _zoom_command(self, pinch_ratio: float) -> GestureCommand:
        if self._active_gesture != self.ZOOM or self._last_pinch_ratio is None:
            self._transition_to(self.ZOOM)
            self._last_pinch_ratio = pinch_ratio
            return GestureCommand(self.ZOOM)
        delta = float(np.clip(pinch_ratio - self._last_pinch_ratio, -0.12, 0.12))
        self._last_pinch_ratio = pinch_ratio
        return GestureCommand(self.ZOOM, 0.0, delta)

    def _reset_pose_command(self, now: float) -> GestureCommand:
        if self._active_gesture != self.FIST:
            self._transition_to(self.FIST)
            self._fist_started_at = now
            self._reset_latched = False
        if (
            not self._reset_latched
            and self._fist_started_at is not None
            and now - self._fist_started_at >= self._reset_hold_seconds
        ):
            self._reset_latched = True
            return GestureCommand(self.RESET)
        return GestureCommand(self.FIST)

    def _transition_to(self, gesture: str) -> None:
        self._active_gesture = gesture
        self._last_palm_center = None
        self._last_pinch_ratio = None
        if gesture != self.FIST:
            self._fist_started_at = None
            self._reset_latched = False

    def reset(self) -> None:
        """Forget smoothing and active gesture state."""
        self._smoothed = None
        self._transition_to(self.NONE)
