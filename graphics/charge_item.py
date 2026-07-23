"""Reusable OpenGL representation of one point charge."""

from __future__ import annotations

import numpy as np
import pyqtgraph.opengl as gl

from physics_engine.sources import PointCharge


class ChargeItem:
    """Sphere and label updated in place from a physical charge."""

    def __init__(self, charge: PointCharge, radius: float = 0.04) -> None:
        self.charge = charge
        self.radius = radius
        mesh = gl.MeshData.sphere(rows=12, cols=24, radius=radius)
        self.mesh = gl.GLMeshItem(
            meshdata=mesh,
            smooth=True,
            shader="shaded",
            glOptions="opaque",
        )
        self.label = gl.GLTextItem(color=(235, 235, 245, 255))
        self.hovered = False
        self.update()

    @property
    def items(self) -> tuple[gl.GLMeshItem, gl.GLTextItem]:
        return self.mesh, self.label

    def update(self) -> None:
        """Update pose, sign color, selection highlight, and text."""
        selected = self.charge.selected_by_hand is not None
        if selected:
            color = (1.0, 0.85, 0.18, 1.0)
        elif self.hovered:
            color = (0.35, 1.0, 0.95, 1.0)
        elif self.charge.charge_coulomb >= 0:
            color = (1.0, 0.18, 0.12, 1.0)
        else:
            color = (0.15, 0.40, 1.0, 1.0)
        self.mesh.setColor(color)
        self.mesh.resetTransform()
        self.mesh.translate(*self.charge.position)
        sign = "+" if self.charge.charge_coulomb >= 0 else "−"
        owner = f" [{self.charge.selected_by_hand}]" if selected else ""
        value = abs(self.charge.charge_coulomb) * 1e6
        self.label.setData(
            pos=self.charge.position + np.array([0.0, 0.0, self.radius * 1.4]),
            text=f"{sign}{value:.2g} µC{owner}",
        )
        self.mesh.setVisible(self.charge.visible)
        self.label.setVisible(self.charge.visible)
