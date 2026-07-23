"""Camera-free ownership, picking, depth clutch, and tracking tests."""

from __future__ import annotations

import numpy as np

from interaction.hand_object_controller import HandObjectConfig, HandObjectController
from interaction.interaction_models import HandCursor, HandId
from interaction.object_picker import ObjectPicker, ProjectedObject
from interaction.screen_world_mapper import CameraFrame, ScreenWorldMapper
from interaction.two_hand_controller import TwoHandController
from physics_engine.sources import PointCharge


def cursor(
    hand: HandId,
    x: float,
    pinch: float = 0.1,
    palm_size: float = 0.2,
    object_grab: float | None = None,
) -> HandCursor:
    return HandCursor(
        hand,
        tuple(),
        (x, 0.5),
        pinch,
        palm_size,
        object_cursor_normalized=(x, 0.5),
        object_grab_distance_normalized=object_grab,
    )


class FakeScene:
    def __init__(self) -> None:
        self.charges = [
            PointCharge(np.array([-0.2, 0.0, 0.0]), 1e-6),
            PointCharge(np.array([0.2, 0.0, 0.0]), -1e-6),
        ]
        frame = CameraFrame(
            np.array([0.0, 0.0, 1.0]),
            np.array([0.0, 0.0, -1.0]),
            np.array([1.0, 0.0, 0.0]),
            np.array([0.0, 1.0, 0.0]),
            100,
            100,
            60.0,
        )
        self.mapper = ScreenWorldMapper(frame)
        self.final_updates: list[str] = []

    def screen_mapper(self) -> ScreenWorldMapper:
        return self.mapper

    def pick_charge(self, cursor_px: tuple[float, float]) -> str | None:
        return self.charges[0].id if cursor_px[0] < 50 else self.charges[1].id

    def interaction_moved(self, charge: PointCharge, final: bool) -> None:
        if final:
            self.final_updates.append(charge.id)


def test_screen_picker_uses_radius_and_depth() -> None:
    picker = ObjectPicker(extra_threshold_px=2)
    objects = [
        ProjectedObject("far", (50, 50), 3.0, 8.0),
        ProjectedObject("near", (50, 50), 1.0, 8.0),
    ]
    assert picker.pick((52, 50), objects) == "near"
    assert picker.pick((80, 80), objects) is None


def test_two_hands_own_distinct_objects_and_release_independently() -> None:
    ownership = TwoHandController()
    assert ownership.acquire(HandId.LEFT, "positive")
    assert ownership.acquire(HandId.RIGHT, "negative")
    assert not ownership.acquire(HandId.RIGHT, "positive")
    ownership.release(HandId.LEFT)
    assert ownership.owner_of("negative") == HandId.RIGHT


def test_grab_has_no_initial_jump_and_depth_is_relative() -> None:
    scene = FakeScene()
    controller = HandObjectController(
        HandObjectConfig(grab_confirm_frames=1, release_confirm_frames=1)
    )
    initial = scene.charges[0].position.copy()
    controller.update([cursor(HandId.LEFT, 0.33)], scene)
    assert np.allclose(scene.charges[0].position, initial)
    controller.update([cursor(HandId.LEFT, 0.33, palm_size=0.3)], scene)
    assert scene.charges[0].position[2] > initial[2]


def test_two_hands_move_and_one_release_does_not_release_other() -> None:
    scene = FakeScene()
    controller = HandObjectController(
        HandObjectConfig(grab_confirm_frames=1, release_confirm_frames=1)
    )
    controller.update([cursor(HandId.LEFT, 0.33), cursor(HandId.RIGHT, 0.67)], scene)
    assert all(charge.selected_by_hand for charge in scene.charges)
    controller.update(
        [cursor(HandId.LEFT, 0.33, pinch=0.7), cursor(HandId.RIGHT, 0.67)],
        scene,
    )
    assert scene.charges[0].selected_by_hand is None
    assert scene.charges[1].selected_by_hand == HandId.RIGHT.value


def test_tracking_loss_releases_only_missing_hand_without_motion() -> None:
    scene = FakeScene()
    controller = HandObjectController(
        HandObjectConfig(grab_confirm_frames=1, tracking_loss_frames=2)
    )
    controller.update([cursor(HandId.LEFT, 0.33), cursor(HandId.RIGHT, 0.67)], scene)
    right_position = scene.charges[1].position.copy()
    controller.update([cursor(HandId.RIGHT, 0.67)], scene)
    controller.update([cursor(HandId.RIGHT, 0.67)], scene)
    assert scene.charges[0].selected_by_hand is None
    assert scene.charges[1].selected_by_hand == HandId.RIGHT.value
    assert np.allclose(scene.charges[1].position, right_position)
    assert controller.ownership.any_owned


def test_manual_release_freezes_position_and_ownership_blocks_camera() -> None:
    scene = FakeScene()
    controller = HandObjectController(
        HandObjectConfig(grab_confirm_frames=1, release_confirm_frames=1)
    )
    controller.update([cursor(HandId.LEFT, 0.33)], scene)
    assert controller.ownership.any_owned
    controller.update([cursor(HandId.LEFT, 0.4)], scene)
    controller.update([cursor(HandId.LEFT, 0.4, pinch=0.7)], scene)
    released_position = scene.charges[0].position.copy()
    controller.update([cursor(HandId.LEFT, 0.8, pinch=0.7)], scene)
    assert not controller.ownership.any_owned
    assert np.allclose(scene.charges[0].position, released_position)


def test_two_finger_pinch_does_not_grab_without_middle_finger() -> None:
    scene = FakeScene()
    controller = HandObjectController(HandObjectConfig(grab_confirm_frames=1))

    controller.update([cursor(HandId.LEFT, 0.33, pinch=0.1, object_grab=0.7)], scene)
    assert not controller.ownership.any_owned

    controller.update([cursor(HandId.LEFT, 0.33, pinch=0.1, object_grab=0.2)], scene)
    assert controller.ownership.any_owned


def test_landmark_measurement_separates_zoom_pinch_from_three_finger_grab() -> None:
    points = [(0.5, 0.7, 0.0)] * 21
    points[5] = (0.4, 0.6, 0.0)
    points[17] = (0.6, 0.6, 0.0)
    points[4] = (0.40, 0.20, 0.0)
    points[8] = (0.41, 0.20, 0.0)
    points[12] = (0.65, 0.20, 0.0)

    two_finger = HandCursor.from_landmarks(HandId.LEFT, points)
    points[12] = (0.405, 0.20, 0.0)
    three_finger = HandCursor.from_landmarks(HandId.LEFT, points)

    assert two_finger.pinch_distance_normalized < 0.1
    assert two_finger.object_grab_distance > 1.0
    assert three_finger.object_grab_distance < 0.1
