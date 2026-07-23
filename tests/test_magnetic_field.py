"""Direction, scaling, and symmetry checks for magnetic fields."""

import numpy as np

from physics_engine.magnetic_field import (
    current_loop_field,
    magnetic_dipole_field,
    straight_wire_field,
)
from physics_engine.sources import CurrentLoop, MagneticDipole, StraightWire


def test_straight_wire_uses_right_hand_rule_and_inverse_radius() -> None:
    wire = StraightWire(np.zeros(3), np.array([0.0, 0.0, 1.0]), 3.0)
    near = straight_wire_field(np.array([0.1, 0.0, 0.0]), wire, 1e-8)
    far = straight_wire_field(np.array([0.2, 0.0, 0.0]), wire, 1e-8)
    assert near[1] > 0
    assert np.isclose(np.linalg.norm(near) / np.linalg.norm(far), 2.0, rtol=1e-4)


def test_magnetic_dipole_points_along_moment_on_axis() -> None:
    dipole = MagneticDipole(np.zeros(3), np.array([0.0, 0.0, 1.0]))
    field = magnetic_dipole_field(np.array([0.0, 0.0, 0.4]), dipole, 1e-8)
    assert field[2] > 0
    assert np.allclose(field[:2], 0.0, atol=1e-15)


def test_current_loop_has_axial_symmetry() -> None:
    loop = CurrentLoop(np.zeros(3), np.array([0.0, 0.0, 1.0]), 0.2, 5.0)
    points = np.array([[0.0, 0.0, 0.15], [0.0, 0.0, -0.15]])
    field = current_loop_field(points, loop, segments=128, softening_m=1e-5)
    assert np.allclose(field[:, :2], 0.0, atol=1e-10)
    assert field[0, 2] > 0
    assert field[1, 2] > 0
    assert np.isclose(field[0, 2], field[1, 2], rtol=1e-5)
