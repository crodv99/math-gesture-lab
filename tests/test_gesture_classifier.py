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


def test_held_fist_resets_once() -> None:
    classifier = GestureClassifier(smoothing=1.0, reset_hold_seconds=0.7)
    fist = open_hand()
    for tip, pip in ((4, 3), (8, 6), (12, 10), (16, 14), (20, 18)):
        fist[tip] = fist[pip]

    assert classifier.update(fist, timestamp=1.0).name == GestureClassifier.FIST
    assert classifier.update(fist, timestamp=1.5).name == GestureClassifier.FIST
    assert classifier.update(fist, timestamp=1.8).name == GestureClassifier.RESET
    assert classifier.update(fist, timestamp=2.0).name == GestureClassifier.FIST


def test_missing_hand_clears_active_state() -> None:
    classifier = GestureClassifier(smoothing=1.0)
    classifier.update(open_hand())
    assert classifier.update([]).name == GestureClassifier.NONE
    assert classifier.update(open_hand()).delta_x == 0.0
