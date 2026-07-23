"""Screen-space picking that respects projected radius and depth."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ProjectedObject:
    object_id: str
    screen_xy: tuple[float, float]
    depth: float
    radius_px: float
    visible: bool = True


class ObjectPicker:
    """Select the nearest visible projected sphere under a cursor."""

    def __init__(self, extra_threshold_px: float = 14.0) -> None:
        self.extra_threshold_px = extra_threshold_px

    def pick(
        self, cursor_px: tuple[float, float], objects: list[ProjectedObject]
    ) -> str | None:
        """Return closest screen hit, using depth as a tie-breaker."""
        cursor = np.asarray(cursor_px, dtype=np.float64)
        candidates: list[tuple[float, float, str]] = []
        for item in objects:
            if not item.visible or item.depth <= 0:
                continue
            distance = float(np.linalg.norm(cursor - item.screen_xy))
            if distance <= max(4.0, item.radius_px) + self.extra_threshold_px:
                candidates.append((distance, item.depth, item.object_id))
        return min(candidates)[2] if candidates else None
