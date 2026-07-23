"""Perspective screen/world mapping and ray-plane intersection."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CameraFrame:
    position: np.ndarray
    forward: np.ndarray
    right: np.ndarray
    up: np.ndarray
    viewport_width: int
    viewport_height: int
    field_of_view_deg: float = 60.0


class ScreenWorldMapper:
    """Project points and construct rays using the active camera basis."""

    def __init__(self, frame: CameraFrame) -> None:
        self.frame = frame
        self._focal = frame.viewport_height / (
            2.0 * np.tan(np.radians(frame.field_of_view_deg) * 0.5)
        )

    def project(
        self, world: np.ndarray, radius_world: float = 0.0
    ) -> tuple[float, float, float, float]:
        """Return screen x/y, forward depth, and projected radius."""
        relative = np.asarray(world, dtype=np.float64) - self.frame.position
        depth = float(np.dot(relative, self.frame.forward))
        safe_depth = max(depth, 1e-8)
        x = (
            self.frame.viewport_width * 0.5
            + np.dot(relative, self.frame.right) * self._focal / safe_depth
        )
        y = (
            self.frame.viewport_height * 0.5
            - np.dot(relative, self.frame.up) * self._focal / safe_depth
        )
        radius = abs(radius_world * self._focal / safe_depth)
        return float(x), float(y), depth, float(radius)

    def ray(self, screen_xy: tuple[float, float]) -> tuple[np.ndarray, np.ndarray]:
        """Return camera origin and normalized ray through a screen pixel."""
        x = (screen_xy[0] - self.frame.viewport_width * 0.5) / self._focal
        y = -(screen_xy[1] - self.frame.viewport_height * 0.5) / self._focal
        direction = self.frame.forward + x * self.frame.right + y * self.frame.up
        direction /= np.linalg.norm(direction)
        return self.frame.position.copy(), direction

    def intersect_plane(
        self,
        screen_xy: tuple[float, float],
        plane_point: np.ndarray,
        plane_normal: np.ndarray,
    ) -> np.ndarray | None:
        """Intersect a screen ray with a camera-parallel clutch plane."""
        origin, direction = self.ray(screen_xy)
        denominator = float(np.dot(direction, plane_normal))
        if abs(denominator) < 1e-8:
            return None
        distance = float(np.dot(plane_point - origin, plane_normal) / denominator)
        if distance <= 0:
            return None
        return origin + distance * direction
