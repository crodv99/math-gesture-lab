"""Reusable OpenGL line collection."""

from __future__ import annotations

import numpy as np
import pyqtgraph.opengl as gl


class FieldLinesItem:
    def __init__(self) -> None:
        self.items: list[gl.GLLinePlotItem] = []

    def attach(self, view: gl.GLViewWidget) -> None:
        self._view = view

    def update(self, lines: list[np.ndarray], color: tuple[float, ...]) -> None:
        """Reuse line items and hide excess buffers."""
        while len(self.items) < len(lines):
            item = gl.GLLinePlotItem(
                mode="line_strip", width=1.25, antialias=True, glOptions="translucent"
            )
            self.items.append(item)
            self._view.addItem(item)
        for item, line in zip(self.items, lines, strict=False):
            item.setData(pos=np.asarray(line, dtype=np.float32), color=color)
            item.setVisible(True)
        for item in self.items[len(lines) :]:
            item.setVisible(False)

    def set_visible(self, visible: bool) -> None:
        for item in self.items:
            item.setVisible(visible)
