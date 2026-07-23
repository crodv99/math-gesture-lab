"""Camera coordinate-system regression tests."""

import numpy as np

from vision.camera_worker import (
    compensate_mirrored_camera_rotation,
    mirror_camera_frame,
)


def test_camera_frame_is_mirrored_before_tracking_and_display() -> None:
    frame = np.zeros((2, 4, 3), dtype=np.uint8)
    frame[:, 0] = (10, 20, 30)
    frame[:, -1] = (100, 110, 120)

    mirrored = mirror_camera_frame(frame)

    assert np.array_equal(mirrored[:, 0], frame[:, -1])
    assert np.array_equal(mirrored[:, -1], frame[:, 0])
    assert not np.shares_memory(mirrored, frame)


def test_camera_rotation_opposes_horizontal_and_vertical_palm_motion() -> None:
    horizontal, vertical = compensate_mirrored_camera_rotation(-0.04, 0.03)

    assert horizontal == 0.04
    assert vertical == -0.03
