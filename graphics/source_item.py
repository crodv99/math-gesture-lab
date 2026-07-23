"""OpenGL geometry for magnetic sources."""

from __future__ import annotations

import numpy as np
import pyqtgraph.opengl as gl

from physics_engine.sources import CurrentLoop, MagneticDipole, StraightWire


def source_geometry(
    source: StraightWire | CurrentLoop | MagneticDipole,
) -> gl.GLLinePlotItem:
    """Build a compact line representation including current direction."""
    if isinstance(source, StraightWire):
        points = np.stack(
            (source.origin - source.direction, source.origin + source.direction)
        )
        color = (1.0, 0.65, 0.12, 1.0)
    elif isinstance(source, CurrentLoop):
        helper = np.array([1.0, 0.0, 0.0])
        if abs(np.dot(helper, source.normal)) > 0.9:
            helper = np.array([0.0, 1.0, 0.0])
        first = np.cross(source.normal, helper)
        first /= np.linalg.norm(first)
        second = np.cross(source.normal, first)
        angles = np.linspace(0, 2 * np.pi, 97)
        points = source.center + source.radius_m * (
            np.cos(angles)[:, None] * first + np.sin(angles)[:, None] * second
        )
        color = (1.0, 0.45, 0.1, 1.0)
    else:
        moment = source.magnetic_moment
        norm = max(float(np.linalg.norm(moment)), 1e-12)
        direction = moment / norm
        points = np.stack(
            (source.position - 0.12 * direction, source.position + 0.12 * direction)
        )
        color = (0.85, 0.2, 1.0, 1.0)
    return gl.GLLinePlotItem(pos=points, color=color, width=4.0, antialias=True)
