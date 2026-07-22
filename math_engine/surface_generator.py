"""Numerical mesh creation for 3D surfaces."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SurfaceData:
    """Arrays and display information for a generated surface."""

    x: np.ndarray
    y: np.ndarray
    z: np.ndarray
    z_center: float
    z_scale: float


class SurfaceGenerator:
    """Generate validated, finite meshes from NumPy callables."""

    MIN_RESOLUTION = 10
    MAX_RESOLUTION = 300

    def generate(
        self,
        function: Callable[[np.ndarray, np.ndarray], np.ndarray],
        xmin: float,
        xmax: float,
        ymin: float,
        ymax: float,
        resolution: int = 100,
    ) -> SurfaceData:
        """Create a surface mesh and replace isolated non-finite values."""
        values = np.asarray([xmin, xmax, ymin, ymax], dtype=float)
        if not np.all(np.isfinite(values)):
            raise ValueError("Los límites deben ser números finitos.")
        if xmin >= xmax:
            raise ValueError("xmin debe ser menor que xmax.")
        if ymin >= ymax:
            raise ValueError("ymin debe ser menor que ymax.")
        if not self.MIN_RESOLUTION <= resolution <= self.MAX_RESOLUTION:
            raise ValueError(
                f"La resolución debe estar entre {self.MIN_RESOLUTION} "
                f"y {self.MAX_RESOLUTION}."
            )

        x_values = np.linspace(xmin, xmax, resolution, dtype=np.float64)
        y_values = np.linspace(ymin, ymax, resolution, dtype=np.float64)
        x_grid, y_grid = np.meshgrid(x_values, y_values, indexing="ij")
        with np.errstate(all="ignore"):
            raw_z = function(x_grid, y_grid)
        try:
            z_grid = np.asarray(raw_z, dtype=np.float64)
            z_grid = np.broadcast_to(z_grid, x_grid.shape).copy()
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "La función no produjo valores numéricos válidos."
            ) from exc

        finite_mask = np.isfinite(z_grid)
        if not np.any(finite_mask):
            raise ValueError("La función no tiene valores finitos en este dominio.")
        finite_values = z_grid[finite_mask]
        lower, upper = np.percentile(finite_values, [2.0, 98.0])
        if not np.isfinite(lower) or not np.isfinite(upper):
            raise ValueError("No fue posible calcular una escala para la superficie.")
        if np.isclose(lower, upper):
            lower = float(np.min(finite_values))
            upper = float(np.max(finite_values))
        replacement = float(np.median(finite_values))
        z_grid[~finite_mask] = replacement
        z_grid = np.clip(z_grid, lower, upper)
        center = float((lower + upper) / 2.0)
        scale = float(max(upper - lower, np.finfo(float).eps))
        return SurfaceData(x_values, y_values, z_grid, center, scale)
