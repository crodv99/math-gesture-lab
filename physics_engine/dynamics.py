"""Stable fixed-step Coulomb dynamics for point charges."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

import numpy as np

from physics_engine.electric_field import force_on_charges
from physics_engine.sources import PointCharge


class SimulationMode(StrEnum):
    MANUAL = "MANUAL"
    PAUSED = "PAUSED"
    PHYSICS = "PHYSICS"


@dataclass(frozen=True)
class DynamicsConfig:
    """Safety and integration parameters for semi-implicit Euler."""

    timestep_s: float = 1.0 / 240.0
    damping_per_second: float = 0.8
    max_acceleration: float = 250.0
    max_velocity: float = 8.0
    softening_m: float = 0.015
    minimum_distance_m: float = 0.025
    collisions_enabled: bool = True
    collision_restitution: float = 0.05
    release_momentum_fraction: float = 0.0
    max_substeps: int = 8


def step_charges(
    charges: list[PointCharge], config: DynamicsConfig, dt: float | None = None
) -> np.ndarray:
    """Advance movable, unheld charges and return their net forces."""
    if not charges:
        return np.empty((0, 3))
    timestep = config.timestep_s if dt is None else float(dt)
    if timestep <= 0 or not np.isfinite(timestep):
        raise ValueError("El timestep debe ser positivo y finito")
    old_positions = np.stack([charge.position.copy() for charge in charges])
    old_velocities = np.stack([charge.velocity.copy() for charge in charges])
    forces = force_on_charges(charges, config.softening_m)
    try:
        for index, charge in enumerate(charges):
            if charge.fixed or charge.selected_by_hand is not None:
                continue
            acceleration = forces[index] / charge.mass_kg
            acceleration = _limit_vector(acceleration, config.max_acceleration)
            charge.velocity += acceleration * timestep
            charge.velocity *= np.exp(-config.damping_per_second * timestep)
            charge.velocity = _limit_vector(charge.velocity, config.max_velocity)
            charge.position += charge.velocity * timestep
        if config.collisions_enabled:
            _separate_overlaps(charges, config)
        state = np.concatenate(
            [
                np.stack([charge.position for charge in charges]),
                np.stack([charge.velocity for charge in charges]),
            ]
        )
        if not np.all(np.isfinite(state)):
            raise FloatingPointError("La simulación produjo valores no finitos")
    except Exception:
        for charge, position, velocity in zip(
            charges, old_positions, old_velocities, strict=True
        ):
            charge.position[:] = position
            charge.velocity[:] = velocity
        raise
    return forces


def _limit_vector(vector: np.ndarray, maximum: float) -> np.ndarray:
    magnitude = float(np.linalg.norm(vector))
    if magnitude <= maximum or magnitude <= 1e-15:
        return vector
    return vector * (maximum / magnitude)


def _separate_overlaps(charges: list[PointCharge], config: DynamicsConfig) -> None:
    for first_index in range(len(charges)):
        for second_index in range(first_index + 1, len(charges)):
            first = charges[first_index]
            second = charges[second_index]
            displacement = second.position - first.position
            distance = float(np.linalg.norm(displacement))
            if distance >= config.minimum_distance_m:
                continue
            direction = (
                displacement / distance
                if distance > 1e-12
                else np.array([1.0, 0.0, 0.0])
            )
            correction = 0.5 * (config.minimum_distance_m - distance) * direction
            if not first.fixed and first.selected_by_hand is None:
                first.position -= correction
            if not second.fixed and second.selected_by_hand is None:
                second.position += correction
            relative_speed = float(np.dot(second.velocity - first.velocity, direction))
            if relative_speed < 0:
                impulse = -(1.0 + config.collision_restitution) * relative_speed * 0.5
                if not first.fixed:
                    first.velocity -= impulse * direction
                if not second.fixed:
                    second.velocity += impulse * direction
