"""Coulomb dynamics behavior for movable and fixed charges."""

import numpy as np

from physics_engine.dynamics import DynamicsConfig, step_charges
from physics_engine.sources import PointCharge


def test_opposites_attract_and_equal_charges_repel() -> None:
    config = DynamicsConfig(timestep_s=0.01, damping_per_second=0.0)
    opposite = [
        PointCharge(np.array([-0.1, 0.0, 0.0]), 1e-8, 1.0),
        PointCharge(np.array([0.1, 0.0, 0.0]), -1e-8, 1.0),
    ]
    step_charges(opposite, config)
    assert opposite[0].velocity[0] > 0
    assert opposite[1].velocity[0] < 0

    equal = [
        PointCharge(np.array([-0.1, 0.0, 0.0]), 1e-8, 1.0),
        PointCharge(np.array([0.1, 0.0, 0.0]), 1e-8, 1.0),
    ]
    step_charges(equal, config)
    assert equal[0].velocity[0] < 0
    assert equal[1].velocity[0] > 0


def test_fixed_and_held_charges_do_not_move() -> None:
    fixed = PointCharge(np.array([-0.1, 0.0, 0.0]), 1e-8, 1.0, fixed=True)
    held = PointCharge(np.array([0.1, 0.0, 0.0]), -1e-8, 1.0)
    held.selected_by_hand = "RIGHT"
    positions = [fixed.position.copy(), held.position.copy()]
    step_charges([fixed, held], DynamicsConfig(timestep_s=0.01))
    assert np.array_equal(fixed.position, positions[0])
    assert np.array_equal(held.position, positions[1])
