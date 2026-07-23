"""Independent pinch clutches for manipulating two physical objects."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from interaction.interaction_models import (
    HandControlState,
    HandCursor,
    HandId,
    HandInteractionState,
)
from interaction.screen_world_mapper import ScreenWorldMapper
from interaction.two_hand_controller import TwoHandController
from physics_engine.sources import PointCharge

DEBUG_INTERACTION = False


class InteractiveScene(Protocol):
    charges: list[PointCharge]

    def screen_mapper(self) -> ScreenWorldMapper: ...

    def pick_charge(self, cursor_px: tuple[float, float]) -> str | None: ...

    def interaction_moved(self, charge: PointCharge, final: bool) -> None: ...


@dataclass(frozen=True)
class HandObjectConfig:
    grab_enter_threshold: float = 0.38
    grab_exit_threshold: float = 0.55
    grab_confirm_frames: int = 4
    release_confirm_frames: int = 3
    tracking_loss_frames: int = 4
    depth_enabled: bool = True
    depth_deadzone: float = 0.035
    depth_sensitivity_m: float = 0.35
    max_depth_step_m: float = 0.04
    position_smoothing: float = 0.55
    release_momentum_fraction: float = 0.0


class HandObjectController:
    """Pick and move two different charges with independent hand clutches."""

    def __init__(self, config: HandObjectConfig | None = None) -> None:
        self.config = config or HandObjectConfig()
        self.ownership = TwoHandController()
        self.states = {hand: HandControlState() for hand in HandId}

    def update(self, cursors: list[HandCursor], scene: InteractiveScene) -> None:
        """Process one camera frame on the GUI thread."""
        observed = {cursor.hand_id: cursor for cursor in cursors}
        for hand in HandId:
            cursor = observed.get(hand)
            if cursor is None:
                self._missing(hand, scene)
            else:
                self._update_hand(cursor, scene)

    def _update_hand(self, cursor: HandCursor, scene: InteractiveScene) -> None:
        state = self.states[cursor.hand_id]
        state.missing_frames = 0
        mapper = scene.screen_mapper()
        cursor_px = (
            cursor.object_cursor[0] * mapper.frame.viewport_width,
            cursor.object_cursor[1] * mapper.frame.viewport_height,
        )
        if state.owned_object_id is not None:
            self._update_owned(cursor, cursor_px, scene, mapper)
            return
        hovered = scene.pick_charge(cursor_px)
        state.hover_object_id = hovered
        grabbing = cursor.object_grab_distance <= self.config.grab_enter_threshold
        if hovered is not None and grabbing:
            state.state = HandInteractionState.PINCH_CANDIDATE
            state.candidate_frames += 1
            if state.candidate_frames >= self.config.grab_confirm_frames:
                self._begin_grab(cursor, cursor_px, hovered, scene, mapper)
        else:
            state.candidate_frames = 0
            state.state = (
                HandInteractionState.HOVER if hovered else HandInteractionState.IDLE
            )

    def _begin_grab(
        self,
        cursor: HandCursor,
        cursor_px: tuple[float, float],
        object_id: str,
        scene: InteractiveScene,
        mapper: ScreenWorldMapper,
    ) -> None:
        if not self.ownership.acquire(cursor.hand_id, object_id):
            return
        charge = self._charge(scene, object_id)
        state = self.states[cursor.hand_id]
        plane_normal = mapper.frame.forward.copy()
        hit = mapper.intersect_plane(cursor_px, charge.position, plane_normal)
        if hit is None:
            self.ownership.release(cursor.hand_id)
            return
        state.state = HandInteractionState.GRABBING_OBJECT
        state.owned_object_id = object_id
        state.grab_plane_point = charge.position.copy()
        state.grab_plane_normal = plane_normal
        state.grab_offset = charge.position - hit
        state.palm_size_start = cursor.palm_size_normalized
        state.last_position = charge.position.copy()
        state.last_update_time = time.monotonic()
        charge.selected_by_hand = cursor.hand_id.value

    def _update_owned(
        self,
        cursor: HandCursor,
        cursor_px: tuple[float, float],
        scene: InteractiveScene,
        mapper: ScreenWorldMapper,
    ) -> None:
        state = self.states[cursor.hand_id]
        charge = self._charge(scene, state.owned_object_id or "")
        if cursor.object_grab_distance >= self.config.grab_exit_threshold:
            state.release_frames += 1
            state.state = HandInteractionState.RELEASE_CANDIDATE
            if state.release_frames >= self.config.release_confirm_frames:
                self._release(cursor.hand_id, scene)
            return
        state.release_frames = 0
        state.state = HandInteractionState.GRABBING_OBJECT
        if state.grab_plane_point is None or state.grab_plane_normal is None:
            return
        hit = mapper.intersect_plane(
            cursor_px, state.grab_plane_point, state.grab_plane_normal
        )
        if hit is None:
            return
        target = hit + (state.grab_offset if state.grab_offset is not None else 0.0)
        if self.config.depth_enabled and state.palm_size_start:
            ratio_delta = cursor.palm_size_normalized / state.palm_size_start - 1.0
            if abs(ratio_delta) >= self.config.depth_deadzone:
                depth = np.clip(
                    -ratio_delta * self.config.depth_sensitivity_m,
                    -self.config.max_depth_step_m,
                    self.config.max_depth_step_m,
                )
                target = target + depth * mapper.frame.forward
        alpha = self.config.position_smoothing
        previous = charge.position.copy()
        charge.position[:] = alpha * target + (1.0 - alpha) * previous
        now = time.monotonic()
        elapsed = max(now - (state.last_update_time or now), 1e-4)
        if self.config.release_momentum_fraction > 0:
            charge.velocity[:] = (charge.position - previous) / elapsed
        else:
            charge.velocity[:] = 0.0
        state.last_update_time = now
        scene.interaction_moved(charge, final=False)

    def _missing(self, hand: HandId, scene: InteractiveScene) -> None:
        state = self.states[hand]
        state.missing_frames += 1
        state.state = HandInteractionState.TRACKING_LOST
        if state.missing_frames >= self.config.tracking_loss_frames:
            self._release(hand, scene)

    def _release(self, hand: HandId, scene: InteractiveScene) -> None:
        object_id = self.ownership.release(hand)
        if object_id is not None:
            charge = self._charge(scene, object_id)
            charge.velocity *= self.config.release_momentum_fraction
            charge.selected_by_hand = None
            scene.interaction_moved(charge, final=True)
        self.states[hand] = HandControlState()

    @staticmethod
    def _charge(scene: InteractiveScene, object_id: str) -> PointCharge:
        for charge in scene.charges:
            if charge.id == object_id:
                return charge
        raise KeyError(f"No existe la carga {object_id}")
