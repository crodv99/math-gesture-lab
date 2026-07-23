"""World-space cursor overlay for two hands."""

from __future__ import annotations

import numpy as np
import pyqtgraph.opengl as gl

from interaction.interaction_models import HandCursor, HandId
from interaction.screen_world_mapper import ScreenWorldMapper


class InteractionOverlay:
    def __init__(self) -> None:
        self.item = gl.GLScatterPlotItem(size=12.0, pxMode=True)
        self.links = gl.GLLinePlotItem(
            mode="lines", width=1.5, antialias=True, glOptions="translucent"
        )
        self.labels = {
            hand: gl.GLTextItem(color=(225, 235, 255, 255)) for hand in HandId
        }

    def attach(self, view: gl.GLViewWidget) -> None:
        view.addItem(self.item)
        view.addItem(self.links)
        for label in self.labels.values():
            view.addItem(label)

    def update(
        self,
        cursors: list[HandCursor],
        mapper: ScreenWorldMapper,
        targets: dict[HandId, np.ndarray] | None = None,
    ) -> None:
        points: list[np.ndarray] = []
        colors: list[tuple[float, float, float, float]] = []
        links: list[np.ndarray] = []
        visible_hands: set[HandId] = set()
        plane_point = mapper.frame.position + mapper.frame.forward * 0.7
        for cursor in cursors:
            screen = (
                cursor.object_cursor[0] * mapper.frame.viewport_width,
                cursor.object_cursor[1] * mapper.frame.viewport_height,
            )
            point = mapper.intersect_plane(screen, plane_point, mapper.frame.forward)
            if point is not None:
                visible_hands.add(cursor.hand_id)
                points.append(point)
                colors.append(
                    (0.2, 0.8, 1.0, 1.0)
                    if cursor.hand_id == HandId.LEFT
                    else (1.0, 0.4, 0.7, 1.0)
                )
                target = (targets or {}).get(cursor.hand_id)
                text = cursor.hand_id.value
                if target is not None:
                    links.extend((point, target))
                    text += " · Agarrando"
                self.labels[cursor.hand_id].setData(pos=point, text=text)
                self.labels[cursor.hand_id].setVisible(True)
        for hand in set(HandId) - visible_hands:
            self.labels[hand].setVisible(False)
        self.item.setData(
            pos=np.asarray(points).reshape(-1, 3),
            color=np.asarray(colors).reshape(-1, 4),
        )
        self.links.setData(
            pos=np.asarray(links, dtype=np.float32).reshape(-1, 3),
            color=(0.8, 0.9, 1.0, 0.7),
        )
