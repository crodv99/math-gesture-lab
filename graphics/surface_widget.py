"""Interactive OpenGL surface widget."""

from __future__ import annotations

import numpy as np
import pyqtgraph.opengl as gl
from PySide6.QtWidgets import QVBoxLayout, QWidget

from math_engine.surface_generator import SurfaceData


class SurfaceWidget(QWidget):
    """Contain a reusable GL view with grid, axes, and a surface."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.view = gl.GLViewWidget()
        self.view.setBackgroundColor((22, 25, 34))
        layout.addWidget(self.view)
        self._surface: gl.GLSurfacePlotItem | None = None
        self._default_distance = 24.0
        self._create_references()
        self.reset_view()

    def _create_references(self) -> None:
        grid = gl.GLGridItem()
        grid.setSize(20, 20)
        grid.setSpacing(1, 1)
        self.view.addItem(grid)
        axis = gl.GLAxisItem()
        axis.setSize(10, 10, 10)
        self.view.addItem(axis)

    def update_surface(self, data: SurfaceData) -> None:
        """Replace the current surface without rebuilding the view."""
        if self._surface is not None:
            self.view.removeItem(self._surface)

        x_span = float(np.ptp(data.x))
        y_span = float(np.ptp(data.y))
        target_z_span = max(x_span, y_span) * 0.65
        normalized_z = (data.z - data.z_center) * (target_z_span / data.z_scale)
        colors = self._colors_for(normalized_z)
        self._surface = gl.GLSurfacePlotItem(
            x=data.x.astype(np.float32),
            y=data.y.astype(np.float32),
            z=normalized_z.astype(np.float32),
            colors=colors,
            shader="shaded",
            smooth=False,
            computeNormals=True,
        )
        self.view.addItem(self._surface)
        self.view.opts["center"] = self.view.opts["center"].__class__(
            float(np.mean(data.x)), float(np.mean(data.y)), 0.0
        )
        self._default_distance = max(x_span, y_span) * 1.8
        self.view.setCameraPosition(distance=self._default_distance)

    @staticmethod
    def _colors_for(z_values: np.ndarray) -> np.ndarray:
        """Return flattened RGBA colors matching pyqtgraph's vertex array."""
        minimum = float(np.min(z_values))
        span = float(np.ptp(z_values)) or 1.0
        level = (z_values - minimum) / span
        colors = np.empty((*z_values.shape, 4), dtype=np.float32)
        colors[..., 0] = 0.12 + 0.70 * level
        colors[..., 1] = 0.35 + 0.45 * (1.0 - np.abs(level - 0.5) * 2.0)
        colors[..., 2] = 0.95 - 0.65 * level
        colors[..., 3] = 1.0
        # GLSurfacePlotItem flattens its vertices before passing them to MeshData,
        # but pyqtgraph 0.13/0.14 does not flatten the documented 3D color array.
        # Supplying one RGBA row per flattened vertex prevents invalid face indices.
        return colors.reshape(-1, 4)

    def reset_view(self) -> None:
        """Restore a useful isometric camera position."""
        self.view.setCameraPosition(
            distance=self._default_distance, elevation=25, azimuth=45
        )

    def rotate_by_gesture(self, delta_x: float, delta_y: float) -> None:
        """Orbit the camera from normalized palm motion."""
        if abs(delta_x) < 0.002 and abs(delta_y) < 0.002:
            return
        self.view.orbit(delta_x * 150.0, -delta_y * 120.0)

    def zoom_by_gesture(self, delta: float) -> None:
        """Zoom from the incremental normalized thumb-index distance."""
        if abs(delta) < 0.002:
            return
        current = float(self.view.opts["distance"])
        factor = float(np.exp(-delta * 5.0))
        distance = float(
            np.clip(
                current * factor,
                self._default_distance * 0.25,
                self._default_distance * 4.0,
            )
        )
        self.view.setCameraPosition(distance=distance)
