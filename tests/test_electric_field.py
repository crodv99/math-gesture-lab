"""Physical invariants for vectorized electrostatics."""

import numpy as np

from physics_engine.constants import COULOMB_CONSTANT
from physics_engine.electric_field import (
    electric_field_at_points,
    electric_potential_at_points,
    electric_potential_energy,
    force_on_charges,
)
from physics_engine.sources import PointCharge


def charge(x: float, q: float) -> PointCharge:
    return PointCharge(np.array([x, 0.0, 0.0]), q, mass_kg=1.0)


def test_positive_and_negative_field_directions() -> None:
    point = np.array([1.0, 0.0, 0.0])
    positive = electric_field_at_points(point, [charge(0.0, 1e-9)], 1e-6)
    negative = electric_field_at_points(point, [charge(0.0, -1e-9)], 1e-6)
    assert positive[0] > 0
    assert negative[0] < 0


def test_equal_symmetric_charges_cancel_at_center() -> None:
    field = electric_field_at_points(
        np.zeros(3), [charge(-0.2, 1e-9), charge(0.2, 1e-9)], 1e-6
    )
    assert np.allclose(field, 0.0, atol=1e-12)


def test_electric_dipole_points_from_positive_to_negative() -> None:
    field = electric_field_at_points(
        np.zeros(3), [charge(-0.2, 1e-9), charge(0.2, -1e-9)], 1e-6
    )
    assert field[0] > 0


def test_superposition_and_potential_are_additive() -> None:
    points = np.array([[0.3, 0.1, 0.0], [-0.2, 0.2, 0.1]])
    first = charge(-0.1, 2e-9)
    second = charge(0.15, -1e-9)
    combined_field = electric_field_at_points(points, [first, second])
    separate_field = electric_field_at_points(
        points, [first]
    ) + electric_field_at_points(points, [second])
    combined_potential = electric_potential_at_points(points, [first, second])
    separate_potential = electric_potential_at_points(
        points, [first]
    ) + electric_potential_at_points(points, [second])
    assert np.allclose(combined_field, separate_field)
    assert np.allclose(combined_potential, separate_potential)


def test_forces_are_equal_opposite_and_exclude_self() -> None:
    charges = [charge(-0.1, 1e-9), charge(0.1, -2e-9)]
    forces = force_on_charges(charges, 1e-6)
    assert np.allclose(forces[0], -forces[1])
    assert forces[0, 0] > 0


def test_energy_counts_each_pair_once() -> None:
    charges = [charge(0.0, 1e-9), charge(0.5, 2e-9)]
    energy = electric_potential_energy(charges, 1e-12)
    expected = COULOMB_CONSTANT * 2e-18 / 0.5
    assert np.isclose(energy, expected)


def test_softening_prevents_nan_at_charge() -> None:
    source = charge(0.0, 1e-6)
    field = electric_field_at_points(source.position, [source], 0.01)
    potential = electric_potential_at_points(source.position, [source], 0.01)
    assert np.all(np.isfinite(field))
    assert np.isfinite(potential)
