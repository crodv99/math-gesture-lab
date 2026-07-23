"""Vectorized electrostatic field, potential, force, and energy."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from physics_engine.constants import COULOMB_CONSTANT
from physics_engine.sources import PointCharge


def _points(value: np.ndarray) -> np.ndarray:
    points = np.asarray(value, dtype=np.float64)
    if points.ndim < 1 or points.shape[-1] != 3:
        raise ValueError("points debe tener shape (..., 3)")
    if not np.all(np.isfinite(points)):
        raise ValueError("points contiene valores no finitos")
    return points


def _source_arrays(
    charges: Sequence[PointCharge], exclude_ids: set[str] | None = None
) -> tuple[np.ndarray, np.ndarray]:
    selected = [
        charge
        for charge in charges
        if charge.visible and (exclude_ids is None or charge.id not in exclude_ids)
    ]
    if not selected:
        return np.empty((0, 3)), np.empty(0)
    return (
        np.stack([charge.position for charge in selected]),
        np.asarray([charge.charge_coulomb for charge in selected]),
    )


def electric_field_at_points(
    points: np.ndarray,
    charges: Sequence[PointCharge],
    softening_m: float = 1e-3,
    exclude_ids: set[str] | None = None,
) -> np.ndarray:
    """Return E in N/C using softened, fully vectorized superposition."""
    positions = _points(points)
    if softening_m <= 0 or not np.isfinite(softening_m):
        raise ValueError("softening_m debe ser positivo y finito")
    source_positions, source_charges = _source_arrays(charges, exclude_ids)
    if source_charges.size == 0:
        return np.zeros_like(positions)
    displacement = positions[..., None, :] - source_positions
    distance_squared = np.sum(displacement * displacement, axis=-1) + softening_m**2
    inverse_cube = distance_squared**-1.5
    return COULOMB_CONSTANT * np.sum(
        displacement * source_charges[:, None] * inverse_cube[..., None], axis=-2
    )


def electric_potential_at_points(
    points: np.ndarray,
    charges: Sequence[PointCharge],
    softening_m: float = 1e-3,
) -> np.ndarray:
    """Return electric potential in volts with numerical softening."""
    positions = _points(points)
    source_positions, source_charges = _source_arrays(charges)
    if source_charges.size == 0:
        return np.zeros(positions.shape[:-1], dtype=np.float64)
    displacement = positions[..., None, :] - source_positions
    distance = np.sqrt(np.sum(displacement * displacement, axis=-1) + softening_m**2)
    return COULOMB_CONSTANT * np.sum(source_charges / distance, axis=-1)


def force_on_charges(
    charges: Sequence[PointCharge], softening_m: float = 1e-3
) -> np.ndarray:
    """Return net force on each charge while excluding every self-field."""
    if not charges:
        return np.empty((0, 3), dtype=np.float64)
    positions = np.stack([charge.position for charge in charges])
    values = np.asarray([charge.charge_coulomb for charge in charges])
    displacement = positions[:, None, :] - positions[None, :, :]
    distance_squared = np.sum(displacement * displacement, axis=-1) + softening_m**2
    inverse_cube = distance_squared**-1.5
    np.fill_diagonal(inverse_cube, 0.0)
    pair_scale = values[:, None] * values[None, :] * inverse_cube
    return COULOMB_CONSTANT * np.sum(pair_scale[..., None] * displacement, axis=1)


def electric_potential_energy(
    charges: Sequence[PointCharge], softening_m: float = 1e-3
) -> float:
    """Return pair energy once per i<j pair, in joules."""
    if len(charges) < 2:
        return 0.0
    positions = np.stack([charge.position for charge in charges])
    values = np.asarray([charge.charge_coulomb for charge in charges])
    displacement = positions[:, None, :] - positions[None, :, :]
    distance = np.sqrt(np.sum(displacement * displacement, axis=-1) + softening_m**2)
    row, column = np.triu_indices(len(charges), k=1)
    energy = COULOMB_CONSTANT * values[row] * values[column] / distance[row, column]
    return float(np.sum(energy))
