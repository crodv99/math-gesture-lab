"""Tests for landmark-based gesture classification."""

from copy import deepcopy

import pytest

from vision.gesture_classifier import GestureClassifier


def open_hand() -> list[tuple[float, float, float]]:
    """Return a simple upright, normalized 21-point hand."""
    points = [
        (0.50, 0.82, 0.0),
        (0.43, 0.72, 0.0),
        (0.37, 0.63, 0.0),
        (0.28, 0.56, 0.0),
        (0.18, 0.52, 0.0),
        (0.42, 0.63, 0.0),
        (0.40, 0.48, 0.0),
        (0.40, 0.34, 0.0),
        (0.40, 0.20, 0.0),
        (0.50, 0.60, 0.0),
        (0.50, 0.43, 0.0),
        (0.50, 0.28, 0.0),
        (0.50, 0.12, 0.0),
        (0.58, 0.63, 0.0),
        (0.59, 0.48, 0.0),
        (0.60, 0.34, 0.0),
        (0.61, 0.20, 0.0),
        (0.66, 0.67, 0.0),
        (0.68, 0.55, 0.0),
        (0.70, 0.44, 0.0),
        (0.72, 0.33, 0.0),
    ]
    return points


def test_open_palm_motion_produces_rotation() -> None:
    classifier = GestureClassifier(smoothing=1.0)
    first = classifier.update(open_hand())
    moved = [(x + 0.03, y - 0.02, z) for x, y, z in open_hand()]
    second = classifier.update(moved)

    assert first.name == GestureClassifier.ROTATE
    assert second.name == GestureClassifier.ROTATE
    assert second.delta_x == pytest.approx(0.03)
    assert second.delta_y == pytest.approx(-0.02)


def test_pinch_distance_produces_zoom() -> None:
    classifier = GestureClassifier(smoothing=1.0)
    pinched = open_hand()
    pinched[4] = (0.41, 0.20, 0.0)
    first = classifier.update(pinched)
    wider = deepcopy(pinched)
    wider[4] = (0.45, 0.20, 0.0)
    second = classifier.update(wider)

    assert first.name == GestureClassifier.ZOOM
    assert second.name == GestureClassifier.ZOOM
    assert second.delta_y > 0


def test_three_finger_grab_never_produces_camera_zoom() -> None:
    classifier = GestureClassifier(smoothing=1.0)
    two_finger_pinch = open_hand()
    two_finger_pinch[4] = (0.41, 0.20, 0.0)
    assert classifier.update(two_finger_pinch).name == GestureClassifier.ZOOM

    three_finger_grab = deepcopy(two_finger_pinch)
    three_finger_grab[12] = (0.42, 0.20, 0.0)
    command = classifier.update(three_finger_grab)

    assert command.name == GestureClassifier.NONE
    assert command.delta_y == 0.0


def test_closed_fist_resets_once_after_one_second() -> None:
    classifier = GestureClassifier(smoothing=1.0)
    fist = open_hand()
    for tip, pip in ((4, 3), (8, 6), (12, 10), (16, 14), (20, 18)):
        fist[tip] = fist[pip]

    assert classifier.update(fist, timestamp=1.0).name == GestureClassifier.FIST
    assert classifier.update(fist, timestamp=1.9).name == GestureClassifier.FIST
    assert classifier.update(fist, timestamp=2.01).name == GestureClassifier.RESET
    assert classifier.update(fist, timestamp=2.2).name == GestureClassifier.FIST


def test_only_pinky_extended_does_not_reset() -> None:
    classifier = GestureClassifier(smoothing=1.0)
    pinky_pose = open_hand()
    for tip, pip in ((4, 3), (8, 6), (12, 10), (16, 14)):
        pinky_pose[tip] = pinky_pose[pip]

    assert classifier.update(pinky_pose, timestamp=1.0).name == GestureClassifier.NONE
    assert classifier.update(pinky_pose, timestamp=2.1).name == GestureClassifier.NONE


def test_missing_hand_clears_active_state() -> None:
    classifier = GestureClassifier(smoothing=1.0)
    classifier.update(open_hand())
    assert classifier.update([]).name == GestureClassifier.NONE
    assert classifier.update(open_hand()).delta_x == 0.0
