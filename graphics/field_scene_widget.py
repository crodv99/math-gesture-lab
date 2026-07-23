"""Interactive OpenGL laboratory scene for electric and magnetic fields."""

from __future__ import annotations

import time
from concurrent.futures import Future, ThreadPoolExecutor
from copy import deepcopy
from dataclasses import dataclass

import numpy as np
import pyqtgraph.opengl as gl
from PySide6.QtCore import Qt, QTimer, Signal, Slot
from PySide6.QtGui import QMouseEvent
from PySide6.QtWidgets import QVBoxLayout, QWidget

from graphics.charge_item import ChargeItem
from graphics.field_lines_item import FieldLinesItem
from graphics.force_arrow_item import ForceArrowItem
from graphics.interaction_overlay import InteractionOverlay
from graphics.source_item import source_geometry
from graphics.vector_field_item import VectorFieldItem
from interaction.hand_object_controller import HandObjectController
from interaction.interaction_models import HandCursor
from interaction.object_picker import ObjectPicker, ProjectedObject
from interaction.screen_world_mapper import CameraFrame, ScreenWorldMapper
from physics_engine.dynamics import DynamicsConfig, SimulationMode, step_charges
from physics_engine.electric_field import (
    electric_field_at_points,
    electric_potential_at_points,
    electric_potential_energy,
    force_on_charges,
)
from physics_engine.field_lines import electric_field_lines
from physics_engine.jobs import GenerationTracker
from physics_engine.magnetic_field import magnetic_field_at_points, moving_charge_field
from physics_engine.scenarios import electric_scenario, source_from_dict, source_to_dict
from physics_engine.sources import (
    CurrentLoop,
    MagneticDipole,
    PointCharge,
    StraightWire,
)
from physics_engine.units import PhysicsScale


class FieldGLViewWidget(gl.GLViewWidget):
    clicked = Signal(float, float)

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit(event.position().x(), event.position().y())
        super().mousePressEvent(event)


@dataclass
class DirtyFlags:
    geometry_dirty: bool = True
    electric_field_dirty: bool = True
    potential_dirty: bool = True
    field_lines_dirty: bool = True
    magnetic_field_dirty: bool = True
    forces_dirty: bool = True

    def fields(self) -> None:
        self.electric_field_dirty = True
        self.potential_dirty = True
        self.field_lines_dirty = True
        self.magnetic_field_dirty = True
        self.forces_dirty = True


class FieldSceneWidget(QWidget):
    """Own physical scene state and update reusable GL items on the GUI thread."""

    selection_changed = Signal(object)
    information_updated = Signal(dict)
    interaction_updated = Signal(dict)
    field_lines_ready = Signal(int, object, object)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.view = FieldGLViewWidget()
        self.view.setBackgroundColor((13, 17, 27))
        self.view.setCameraPosition(distance=1.8, elevation=24, azimuth=40)
        self.view.clicked.connect(self._mouse_pick)
        layout.addWidget(self.view)

        self.scale = PhysicsScale()
        self.dynamics_config = DynamicsConfig(softening_m=self.scale.softening_m)
        self.simulation_mode = SimulationMode.MANUAL
        self.visualization = "Campo eléctrico"
        self.charges: list[PointCharge] = electric_scenario("Dipolo")
        self.magnetic_sources: list[StraightWire | CurrentLoop | MagneticDipole] = [
            StraightWire(np.zeros(3), np.array([0.0, 0.0, 1.0]), 5.0)
        ]
        self.selected_charge_ids: list[str] = []
        self.show_vectors = True
        self.show_lines = True
        self.show_potential = False
        self.show_forces = True
        self.show_magnitude_plane = False
        self.show_moving_charge_field = False
        self.show_labels = True
        self.show_trajectories = False
        self.grid_density = 20
        self.cut_plane = "XY"
        self.loop_segments = 96
        self.dirty = DirtyFlags()
        self.field_update_hz = 0.0
        self.simulation_update_hz = 0.0
        self._last_field_time = time.perf_counter()
        self._last_simulation_time = time.perf_counter()
        self._accumulator = 0.0
        self._last_tick = time.perf_counter()
        self._forces = np.zeros((len(self.charges), 3))
        self._trajectories: dict[str, list[np.ndarray]] = {}
        self._trajectory_items: dict[str, gl.GLLinePlotItem] = {}
        self._cursor_field_magnitudes: dict[str, float] = {}
        self._line_executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="field-lines"
        )
        self._line_generation = GenerationTracker()
        self._line_future: Future[list[np.ndarray]] | None = None
        self._stopping = False

        self.charge_items: dict[str, ChargeItem] = {}
        self.source_items: list[gl.GLLinePlotItem] = []
        self.vector_item = VectorFieldItem()
        self.force_item = ForceArrowItem()
        self.magnitude_item = gl.GLScatterPlotItem(size=5.0, pxMode=True)
        self.lines_item = FieldLinesItem()
        self.lines_item.attach(self.view)
        self.overlay = InteractionOverlay()
        self.overlay.attach(self.view)
        self.potential_item: gl.GLSurfacePlotItem | None = None
        self.view.addItem(self.vector_item.item)
        self.view.addItem(self.force_item.item)
        self.view.addItem(self.magnitude_item)
        self.field_lines_ready.connect(self._accept_field_lines)
        self._create_references()
        self._sync_geometry()
        self._sync_sources()

        self.picker = ObjectPicker()
        self.hand_controller = HandObjectController()
        self._render_timer = QTimer(self)
        self._render_timer.timeout.connect(self._render_tick)
        self._render_timer.start(16)
        self._field_timer = QTimer(self)
        self._field_timer.timeout.connect(self._update_fields)
        self._field_timer.start(75)
        self._lines_timer = QTimer(self)
        self._lines_timer.timeout.connect(self._update_field_lines)
        self._lines_timer.start(550)

    def _create_references(self) -> None:
        grid = gl.GLGridItem()
        grid.setSize(1.2, 1.2)
        grid.setSpacing(0.1, 0.1)
        self.view.addItem(grid)
        axis = gl.GLAxisItem()
        axis.setSize(0.7, 0.7, 0.7)
        self.view.addItem(axis)

    def set_visualization(self, mode: str) -> None:
        self.visualization = mode
        self.show_potential = mode == "Potencial eléctrico"
        self.dirty.fields()
        self._update_visibility()

    def reset_view(self) -> None:
        self.view.setCameraPosition(distance=1.8, elevation=24, azimuth=40)

    def rotate_by_gesture(self, delta_x: float, delta_y: float) -> None:
        if abs(delta_x) >= 0.002 or abs(delta_y) >= 0.002:
            self.view.orbit(delta_x * 150.0, -delta_y * 120.0)

    def zoom_by_gesture(self, delta: float) -> None:
        if abs(delta) < 0.002:
            return
        distance = float(self.view.opts["distance"])
        self.view.setCameraPosition(
            distance=float(np.clip(distance * np.exp(-delta * 5.0), 0.35, 6.0))
        )

    def set_scenario(self, name: str) -> None:
        self.charges = electric_scenario(name)
        self.selected_charge_ids.clear()
        self._sync_geometry()
        self.dirty.fields()

    def add_charge(self, positive: bool = True) -> PointCharge:
        offset = 0.05 * len(self.charges)
        charge = PointCharge(np.array([offset, 0.0, 0.0]), 1e-6 if positive else -1e-6)
        self.charges.append(charge)
        self._sync_geometry()
        self.dirty.fields()
        return charge

    def delete_selected(self) -> None:
        selected = set(self.selected_charge_ids)
        self.charges = [charge for charge in self.charges if charge.id not in selected]
        self.selected_charge_ids.clear()
        self._sync_geometry()
        self.dirty.fields()

    def duplicate_selected(self) -> None:
        selected = [
            charge for charge in self.charges if charge.id in self.selected_charge_ids
        ]
        for charge in selected:
            self.charges.append(
                PointCharge(
                    charge.position + np.array([0.05, 0.05, 0.0]),
                    charge.charge_coulomb,
                    charge.mass_kg,
                    charge.velocity.copy(),
                    charge.fixed,
                )
            )
        self._sync_geometry()
        self.dirty.fields()

    def add_magnetic_source(self, source_type: str) -> None:
        if source_type == "Conductor recto":
            source = StraightWire(np.zeros(3), np.array([0.0, 0.0, 1.0]), 5.0)
        elif source_type == "Espira":
            source = CurrentLoop(np.zeros(3), np.array([0.0, 0.0, 1.0]), 0.2, 5.0)
        else:
            source = MagneticDipole(np.zeros(3), np.array([0.0, 0.0, 0.1]))
        self.magnetic_sources.append(source)
        self._sync_sources()
        self.dirty.magnetic_field_dirty = True

    def update_hands(self, cursors: list[HandCursor]) -> None:
        self.hand_controller.update(cursors, self)
        targets: dict[object, np.ndarray] = {}
        for hand, state in self.hand_controller.states.items():
            if state.owned_object_id:
                charge = next(
                    (item for item in self.charges if item.id == state.owned_object_id),
                    None,
                )
                if charge is not None:
                    targets[hand] = charge.position
        mapper = self.screen_mapper()
        self.overlay.update(cursors, mapper, targets)
        self._cursor_field_magnitudes = {}
        for cursor in cursors:
            screen = (
                cursor.object_cursor[0] * mapper.frame.viewport_width,
                cursor.object_cursor[1] * mapper.frame.viewport_height,
            )
            point = mapper.intersect_plane(screen, np.zeros(3), mapper.frame.forward)
            if point is not None:
                field = electric_field_at_points(
                    point, self.charges, self.scale.softening_m
                )
                self._cursor_field_magnitudes[cursor.hand_id.value] = float(
                    np.linalg.norm(field)
                )
        self._update_hover()
        self.interaction_updated.emit(
            {
                hand.value: self.hand_controller.states[hand].state.value
                for hand in self.hand_controller.states
            }
        )

    def screen_mapper(self) -> ScreenWorldMapper:
        camera = self.view.cameraPosition()
        center = self.view.opts["center"]
        position = np.array([camera.x(), camera.y(), camera.z()], dtype=float)
        target = np.array([center.x(), center.y(), center.z()], dtype=float)
        forward = target - position
        forward /= max(float(np.linalg.norm(forward)), 1e-9)
        world_up = np.array([0.0, 0.0, 1.0])
        right = np.cross(forward, world_up)
        if np.linalg.norm(right) < 1e-6:
            right = np.array([1.0, 0.0, 0.0])
        right /= np.linalg.norm(right)
        up = np.cross(right, forward)
        frame = CameraFrame(
            position,
            forward,
            right,
            up,
            max(1, self.view.width()),
            max(1, self.view.height()),
            float(self.view.opts.get("fov", 60.0)),
        )
        return ScreenWorldMapper(frame)

    def pick_charge(self, cursor_px: tuple[float, float]) -> str | None:
        if self.visualization == "Campo magnético":
            return None
        mapper = self.screen_mapper()
        projected = []
        for charge in self.charges:
            x, y, depth, radius = mapper.project(
                charge.position, self.scale.charge_radius_scene
            )
            projected.append(
                ProjectedObject(charge.id, (x, y), depth, radius, charge.visible)
            )
        return self.picker.pick(cursor_px, projected)

    def interaction_moved(self, charge: PointCharge, final: bool) -> None:
        self.dirty.geometry_dirty = True
        self.dirty.fields()
        if final:
            self._update_fields(force=True)
            self._update_field_lines(force=True)

    def _mouse_pick(self, x: float, y: float) -> None:
        object_id = self.pick_charge((x, y))
        if object_id is None:
            self.selected_charge_ids.clear()
        elif object_id in self.selected_charge_ids:
            self.selected_charge_ids.remove(object_id)
        else:
            self.selected_charge_ids = (self.selected_charge_ids + [object_id])[-2:]
        self.selection_changed.emit(self.selected_charge_ids.copy())
        self._update_hover()

    def _sync_geometry(self) -> None:
        existing = set(self.charge_items)
        current = {charge.id for charge in self.charges}
        for removed in existing - current:
            item = self.charge_items.pop(removed)
            for graphic in item.items:
                self.view.removeItem(graphic)
        for charge in self.charges:
            if charge.id not in self.charge_items:
                item = ChargeItem(charge, self.scale.charge_radius_scene)
                self.charge_items[charge.id] = item
                for graphic in item.items:
                    self.view.addItem(graphic)
            self.charge_items[charge.id].charge = charge
            self.charge_items[charge.id].update()
        self.dirty.geometry_dirty = False

    def _sync_sources(self) -> None:
        for item in self.source_items:
            self.view.removeItem(item)
        self.source_items = [
            source_geometry(source) for source in self.magnetic_sources
        ]
        for item in self.source_items:
            self.view.addItem(item)
        self._update_visibility()

    def _update_hover(self) -> None:
        hovered = {
            state.hover_object_id
            for state in self.hand_controller.states.values()
            if state.hover_object_id
        } | set(self.selected_charge_ids)
        for object_id, item in self.charge_items.items():
            item.hovered = object_id in hovered
            item.update()

    def _sample_points(self) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray]]:
        if self.cut_plane == "3D":
            axis_3d = np.linspace(-0.5, 0.5, min(self.grid_density, 12))
            x_grid, y_grid, z_grid = np.meshgrid(
                axis_3d, axis_3d, axis_3d, indexing="ij"
            )
            grid_3d = np.stack((x_grid, y_grid, z_grid), axis=-1)
            return grid_3d, (x_grid[..., 0], y_grid[..., 0])
        axis = np.linspace(-0.5, 0.5, self.grid_density)
        first, second = np.meshgrid(axis, axis, indexing="ij")
        zeros = np.zeros_like(first)
        if self.cut_plane == "XZ":
            grid = np.stack((first, zeros, second), axis=-1)
        elif self.cut_plane == "YZ":
            grid = np.stack((zeros, first, second), axis=-1)
        else:
            grid = np.stack((first, second, zeros), axis=-1)
        return grid, (first, second)

    def _update_fields(self, force: bool = False) -> None:
        electric = self.visualization in {"Campo eléctrico", "Potencial eléctrico"}
        dirty = (
            self.dirty.electric_field_dirty
            if electric
            else self.dirty.magnetic_field_dirty
        )
        if not force and not dirty:
            return
        started = time.perf_counter()
        points, axes = self._sample_points()
        if electric:
            vectors = electric_field_at_points(
                points, self.charges, self.scale.softening_m
            )
            self.dirty.electric_field_dirty = False
        else:
            vectors = magnetic_field_at_points(
                points,
                self.magnetic_sources,
                self.scale.softening_m,
                self.loop_segments,
            )
            if self.show_moving_charge_field:
                for charge in self.charges:
                    vectors += moving_charge_field(
                        points, charge, self.scale.softening_m
                    )
            self.dirty.magnetic_field_dirty = False
        self.vector_item.update(points, vectors, visual_scale=0.055)
        magnitudes = np.linalg.norm(vectors.reshape(-1, 3), axis=1)
        reference = max(float(np.median(magnitudes)), 1e-30)
        levels = np.clip(np.log1p(magnitudes / reference) / 2.0, 0.0, 1.0)
        magnitude_colors = np.column_stack(
            (
                levels,
                0.25 + 0.5 * (1.0 - levels),
                1.0 - levels,
                np.full_like(levels, 0.6),
            )
        )
        self.magnitude_item.setData(
            pos=points.reshape(-1, 3), color=magnitude_colors.astype(np.float32)
        )
        self._forces = force_on_charges(self.charges, self.scale.softening_m)
        if self.charges:
            self.force_item.update(
                np.stack([charge.position for charge in self.charges]),
                self._forces,
                visual_scale=0.08,
            )
        self.dirty.forces_dirty = False
        if self.show_potential and electric and self.cut_plane != "3D":
            self._update_potential(points, axes)
        elapsed = max(time.perf_counter() - started, 1e-9)
        self.field_update_hz = 1.0 / elapsed
        self._last_field_time = time.perf_counter()
        self._update_visibility()

    def _update_potential(
        self, points: np.ndarray, axes: tuple[np.ndarray, np.ndarray]
    ) -> None:
        potential = electric_potential_at_points(
            points, self.charges, self.scale.softening_m
        )
        finite = potential[np.isfinite(potential)]
        limit = float(np.percentile(np.abs(finite), 92)) if finite.size else 1.0
        visual = np.clip(potential, -limit, limit) / max(limit, 1e-30) * 0.22
        colors = np.empty((*visual.shape, 4), dtype=np.float32)
        level = (visual / 0.22 + 1.0) * 0.5
        colors[..., 0] = level
        colors[..., 1] = 0.25
        colors[..., 2] = 1.0 - level
        colors[..., 3] = 0.72
        if self.potential_item is None:
            self.potential_item = gl.GLSurfacePlotItem(
                x=axes[0][:, 0],
                y=axes[1][0, :],
                z=visual,
                colors=colors.reshape(-1, 4),
                shader="shaded",
                smooth=False,
            )
            self.view.addItem(self.potential_item)
        else:
            self.potential_item.setData(z=visual, colors=colors.reshape(-1, 4))
        self.dirty.potential_dirty = False

    def _update_field_lines(self, force: bool = False) -> None:
        if not force and not self.dirty.field_lines_dirty:
            return
        if self.visualization == "Campo magnético":
            lines = self._magnetic_lines()
            color = (0.75, 0.25, 1.0, 0.7)
            self.lines_item.update(lines, color)
            self.dirty.field_lines_dirty = False
            self._update_visibility()
            return
        generation = self._line_generation.next()
        charges = deepcopy(self.charges)
        bounds = (np.full(3, -0.6), np.full(3, 0.6))
        self.dirty.field_lines_dirty = False
        self._line_future = self._line_executor.submit(
            electric_field_lines,
            charges,
            bounds,
            20,
            220,
            self.scale.softening_m,
        )
        self._line_future.add_done_callback(
            lambda future: self._line_job_finished(generation, future)
        )

    def _line_job_finished(
        self, generation: int, future: Future[list[np.ndarray]]
    ) -> None:
        if self._stopping or future.cancelled():
            return
        try:
            lines = future.result()
        except Exception:
            return
        self.field_lines_ready.emit(generation, lines, (1.0, 0.75, 0.18, 0.7))

    @Slot(int, object, object)
    def _accept_field_lines(
        self, generation: int, lines: list[np.ndarray], color: tuple[float, ...]
    ) -> None:
        if not self._line_generation.is_current(generation):
            return
        self.lines_item.update(lines, color)
        self._update_visibility()

    def _magnetic_lines(self) -> list[np.ndarray]:
        lines: list[np.ndarray] = []
        angles = np.linspace(0.0, 2.0 * np.pi, 100)
        for source in self.magnetic_sources:
            if isinstance(source, StraightWire):
                for radius in (0.12, 0.22, 0.34, 0.46):
                    lines.append(
                        source.origin
                        + np.column_stack(
                            (
                                radius * np.cos(angles),
                                radius * np.sin(angles),
                                np.zeros_like(angles),
                            )
                        )
                    )
        return lines

    def _render_tick(self) -> None:
        now = time.perf_counter()
        elapsed = min(now - self._last_tick, 0.1)
        self._last_tick = now
        if self.simulation_mode == SimulationMode.PHYSICS:
            self._accumulator += elapsed
            substeps = 0
            while (
                self._accumulator >= self.dynamics_config.timestep_s
                and substeps < self.dynamics_config.max_substeps
            ):
                self._forces = step_charges(self.charges, self.dynamics_config)
                self._accumulator -= self.dynamics_config.timestep_s
                substeps += 1
            if substeps:
                self.dirty.geometry_dirty = True
                self.dirty.fields()
                self.simulation_update_hz = substeps / max(elapsed, 1e-9)
        if self.dirty.geometry_dirty:
            self._sync_geometry()
        else:
            for item in self.charge_items.values():
                item.update()
        self._update_trajectories()
        self._emit_information()

    def _update_trajectories(self) -> None:
        for charge in self.charges:
            history = self._trajectories.setdefault(charge.id, [])
            if not history or np.linalg.norm(history[-1] - charge.position) > 0.002:
                history.append(charge.position.copy())
                del history[:-180]
            if charge.id not in self._trajectory_items:
                item = gl.GLLinePlotItem(
                    mode="line_strip",
                    color=(0.7, 0.8, 1.0, 0.45),
                    width=1.0,
                    antialias=True,
                )
                self._trajectory_items[charge.id] = item
                self.view.addItem(item)
            item = self._trajectory_items[charge.id]
            item.setData(pos=np.asarray(history, dtype=np.float32))
            item.setVisible(self.show_trajectories)

    def _update_visibility(self) -> None:
        electric = self.visualization != "Campo magnético"
        self.vector_item.item.setVisible(self.show_vectors)
        self.force_item.item.setVisible(self.show_forces and electric)
        self.magnitude_item.setVisible(self.show_magnitude_plane)
        self.lines_item.set_visible(self.show_lines)
        if self.potential_item is not None:
            self.potential_item.setVisible(self.show_potential and electric)
        for item in self.source_items:
            item.setVisible(not electric)
        for charge_item in self.charge_items.values():
            charge_item.mesh.setVisible(electric and charge_item.charge.visible)
            charge_item.label.setVisible(
                electric and self.show_labels and charge_item.charge.visible
            )

    def _emit_information(self) -> None:
        selected = next(
            (
                charge
                for charge in self.charges
                if charge.id in self.selected_charge_ids
            ),
            None,
        )
        distance = None
        if len(self.selected_charge_ids) == 2:
            chosen = [
                charge
                for charge in self.charges
                if charge.id in self.selected_charge_ids
            ]
            if len(chosen) == 2:
                distance = float(
                    np.linalg.norm(chosen[0].position - chosen[1].position)
                )
        force = np.zeros(3)
        if selected is not None:
            index = self.charges.index(selected)
            if index < len(self._forces):
                force = self._forces[index]
        self.information_updated.emit(
            {
                "count": len(self.charges),
                "selected": selected,
                "force": force,
                "energy": electric_potential_energy(
                    self.charges, self.scale.softening_m
                ),
                "distance": distance,
                "field_hz": self.field_update_hz,
                "simulation_hz": self.simulation_update_hz,
                "cursor_fields": self._cursor_field_magnitudes.copy(),
            }
        )

    def export_state(self) -> dict[str, object]:
        return {
            "version": 1,
            "visualization": self.visualization,
            "simulation_mode": self.simulation_mode.value,
            "sources": [
                source_to_dict(source)
                for source in [*self.charges, *self.magnetic_sources]
            ],
            "visual": {
                "show_vectors": self.show_vectors,
                "show_lines": self.show_lines,
                "show_potential": self.show_potential,
                "show_forces": self.show_forces,
                "show_magnitude_plane": self.show_magnitude_plane,
                "grid_density": self.grid_density,
                "cut_plane": self.cut_plane,
            },
        }

    def import_state(self, state: dict[str, object]) -> None:
        """Replace scene contents from a previously validated JSON mapping."""
        raw_sources = state.get("sources")
        if not isinstance(raw_sources, list):
            raise ValueError("El escenario no contiene sources válidos")
        sources = [
            source_from_dict(item) for item in raw_sources if isinstance(item, dict)
        ]
        self.charges = [item for item in sources if isinstance(item, PointCharge)]
        self.magnetic_sources = [
            item
            for item in sources
            if isinstance(item, (StraightWire, CurrentLoop, MagneticDipole))
        ]
        self.visualization = str(state.get("visualization", "Campo eléctrico"))
        self.simulation_mode = SimulationMode(
            str(state.get("simulation_mode", SimulationMode.MANUAL.value))
        )
        visual = state.get("visual", {})
        if isinstance(visual, dict):
            self.show_vectors = bool(visual.get("show_vectors", True))
            self.show_lines = bool(visual.get("show_lines", True))
            self.show_potential = bool(visual.get("show_potential", False))
            self.show_forces = bool(visual.get("show_forces", True))
            self.show_magnitude_plane = bool(visual.get("show_magnitude_plane", False))
            self.grid_density = int(np.clip(int(visual.get("grid_density", 20)), 8, 50))
            plane = str(visual.get("cut_plane", "XY"))
            self.cut_plane = plane if plane in {"XY", "XZ", "YZ", "3D"} else "XY"
        self.selected_charge_ids.clear()
        self._sync_geometry()
        self.dirty.fields()

    def stop(self) -> None:
        self._stopping = True
        self._render_timer.stop()
        self._field_timer.stop()
        self._lines_timer.stop()
        self._line_executor.shutdown(wait=False, cancel_futures=True)

    @property
    def camera_manipulation_blocked(self) -> bool:
        """Object ownership has priority over camera gestures."""
        manipulating_states = {
            "PINCH_CANDIDATE",
            "GRABBING_OBJECT",
            "RELEASE_CANDIDATE",
        }
        return self.hand_controller.ownership.any_owned or any(
            state.state.value in manipulating_states
            for state in self.hand_controller.states.values()
        )
