"""Camera-independent interaction dataclasses."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

import numpy as np


class HandId(StrEnum):
    LEFT = "LEFT"
    RIGHT = "RIGHT"


class HandInteractionState(StrEnum):
    IDLE = "IDLE"
    HOVER = "HOVER"
    PINCH_CANDIDATE = "PINCH_CANDIDATE"
    GRABBING_OBJECT = "GRABBING_OBJECT"
    RELEASE_CANDIDATE = "RELEASE_CANDIDATE"
    TRACKING_LOST = "TRACKING_LOST"


@dataclass(frozen=True)
class HandCursor:
    """Stable hand identity and normalized interaction measurements."""

    hand_id: HandId
    landmarks: tuple[tuple[float, float, float], ...]
    cursor_normalized: tuple[float, float]
    pinch_distance_normalized: float
    palm_size_normalized: float
    confidence: float = 1.0
    object_cursor_normalized: tuple[float, float] | None = None
    object_grab_distance_normalized: float | None = None

    @classmethod
    def from_landmarks(
        cls,
        hand_id: HandId,
        landmarks: list[tuple[float, float, float]],
        confidence: float = 1.0,
    ) -> HandCursor:
        """Measure independent two-finger zoom and three-finger grab clutches."""
        if len(landmarks) != 21:
            raise ValueError("Se requieren 21 landmarks")
        points = np.asarray(landmarks, dtype=np.float64)
        palm_width = max(float(np.linalg.norm(points[5, :2] - points[17, :2])), 1e-6)
        midpoint = (points[4, :2] + points[8, :2]) * 0.5
        object_cursor = np.mean(points[[4, 8, 12], :2], axis=0)
        palm_size = float(np.linalg.norm(points[0, :2] - points[9, :2]))
        pinch = float(np.linalg.norm(points[4, :2] - points[8, :2])) / palm_width
        grab_distances = (
            np.linalg.norm(points[4, :2] - points[8, :2]),
            np.linalg.norm(points[4, :2] - points[12, :2]),
            np.linalg.norm(points[8, :2] - points[12, :2]),
        )
        object_grab = float(max(grab_distances)) / palm_width
        return cls(
            hand_id,
            tuple(tuple(float(value) for value in point) for point in points),
            (float(midpoint[0]), float(midpoint[1])),
            pinch,
            palm_size,
            confidence,
            (float(object_cursor[0]), float(object_cursor[1])),
            object_grab,
        )

    @property
    def object_cursor(self) -> tuple[float, float]:
        """Return the centroid of thumb, index, and middle fingertips."""
        return self.object_cursor_normalized or self.cursor_normalized

    @property
    def object_grab_distance(self) -> float:
        """Return the normalized spread of all three grab fingertips."""
        value = self.object_grab_distance_normalized
        return self.pinch_distance_normalized if value is None else value


@dataclass
class HandControlState:
    """Mutable clutch state for one hand and at most one object."""

    state: HandInteractionState = HandInteractionState.IDLE
    hover_object_id: str | None = None
    owned_object_id: str | None = None
    candidate_frames: int = 0
    release_frames: int = 0
    missing_frames: int = 0
    grab_plane_point: np.ndarray | None = None
    grab_plane_normal: np.ndarray | None = None
    grab_offset: np.ndarray | None = None
    palm_size_start: float | None = None
    last_position: np.ndarray | None = None
    last_update_time: float | None = None
