"""Regression tests for the OpenGL surface representation."""

import numpy as np
import pyqtgraph.opengl as gl

from graphics.surface_widget import SurfaceWidget


def test_surface_colors_match_flattened_mesh_vertices() -> None:
    """Every OpenGL vertex must have a directly indexable RGBA color."""
    z_values = np.arange(100, dtype=float).reshape(10, 10)
    colors = SurfaceWidget._colors_for(z_values)
    surface = gl.GLSurfacePlotItem(
        x=np.arange(10, dtype=float),
        y=np.arange(10, dtype=float),
        z=z_values,
        colors=colors,
    )

    indexed_colors = surface._meshdata.vertexColors(indexed="faces")

    assert colors.shape == (z_values.size, 4)
    assert indexed_colors.shape == (162, 3, 4)
