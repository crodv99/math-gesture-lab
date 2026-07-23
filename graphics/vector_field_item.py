"""Efficient line-buffer visualization for vector fields."""

from __future__ import annotations

import numpy as np
import pyqtgraph.opengl as gl


class VectorFieldItem:
    """Display compressed vector magnitudes without changing physical arrays."""

    def __init__(self) -> None:
        self.item = gl.GLLinePlotItem(
            mode="lines", width=1.4, antialias=True, glOptions="translucent"
        )
        self.physical_vectors = np.empty((0, 3))

    def update(
        self,
        points: np.ndarray,
        vectors: np.ndarray,
        visual_scale: float = 0.1,
    ) -> None:
        """Update a single GL line buffer with log-compressed arrows."""
        positions = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        values = np.asarray(vectors, dtype=np.float64).reshape(-1, 3)
        self.physical_vectors = values.copy()
        magnitudes = np.linalg.norm(values, axis=1)
        directions = np.divide(
            values,
            magnitudes[:, None],
            out=np.zeros_like(values),
            where=magnitudes[:, None] > 1e-30,
        )
        finite = magnitudes[np.isfinite(magnitudes) & (magnitudes > 0)]
        reference = float(np.median(finite)) if finite.size else 1.0
        lengths = visual_scale * np.log1p(magnitudes / max(reference, 1e-30))
        lengths = np.clip(lengths, 0.0, visual_scale * 2.5)
        endpoints = positions + directions * lengths[:, None]
        segments = np.stack((positions, endpoints), axis=1).reshape(-1, 3)
        normalized = np.clip(np.log1p(magnitudes / max(reference, 1e-30)) / 2.0, 0, 1)
        colors = np.empty((len(positions), 2, 4), dtype=np.float32)
        colors[..., 0] = normalized[:, None]
        colors[..., 1] = 0.8 - 0.45 * normalized[:, None]
        colors[..., 2] = 1.0 - normalized[:, None]
        colors[..., 3] = 0.88
        self.item.setData(pos=segments.astype(np.float32), color=colors.reshape(-1, 4))
