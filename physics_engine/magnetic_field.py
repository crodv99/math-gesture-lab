"""Vectorized magnetic fields for wires, loops, dipoles, and moving charges."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from physics_engine.constants import FOUR_PI, VACUUM_PERMEABILITY
from physics_engine.sources import (
    CurrentLoop,
    MagneticDipole,
    PointCharge,
    StraightWire,
)


def straight_wire_field(
    points: np.ndarray, wire: StraightWire, softening_m: float = 1e-3
) -> np.ndarray:
    """Field of an infinite conductor using the right-hand rule."""
    values = np.asarray(points, dtype=np.float64)
    relative = values - wire.origin
    parallel = np.sum(relative * wire.direction, axis=-1, keepdims=True)
    radial = relative - parallel * wire.direction
    radial_squared = np.sum(radial * radial, axis=-1) + softening_m**2
    azimuthal = np.cross(wire.direction, radial)
    return (
        VACUUM_PERMEABILITY
        * wire.current_ampere
        / (2.0 * np.pi)
        * azimuthal
        / radial_squared[..., None]
    )


def current_loop_field(
    points: np.ndarray,
    loop: CurrentLoop,
    segments: int = 96,
    softening_m: float = 1e-3,
) -> np.ndarray:
    """Numerically integrate Biot-Savart, vectorized over points and segments."""
    if not 16 <= segments <= 1024:
        raise ValueError("segments debe estar entre 16 y 1024")
    helper = np.array([1.0, 0.0, 0.0])
    if abs(float(np.dot(helper, loop.normal))) > 0.9:
        helper = np.array([0.0, 1.0, 0.0])
    basis_u = np.cross(loop.normal, helper)
    basis_u /= np.linalg.norm(basis_u)
    basis_v = np.cross(loop.normal, basis_u)
    angles = np.linspace(0.0, 2.0 * np.pi, segments + 1)
    vertices = loop.center + loop.radius_m * (
        np.cos(angles)[:, None] * basis_u + np.sin(angles)[:, None] * basis_v
    )
    dl = np.diff(vertices, axis=0)
    midpoint = (vertices[:-1] + vertices[1:]) * 0.5
    displacement = np.asarray(points, dtype=np.float64)[..., None, :] - midpoint
    distance_squared = np.sum(displacement * displacement, axis=-1) + softening_m**2
    terms = np.cross(dl, displacement) / (distance_squared**1.5)[..., None]
    return VACUUM_PERMEABILITY * loop.current_ampere / FOUR_PI * np.sum(terms, axis=-2)


def magnetic_dipole_field(
    points: np.ndarray, dipole: MagneticDipole, softening_m: float = 1e-3
) -> np.ndarray:
    """Return the softened ideal magnetic dipole field in teslas."""
    displacement = np.asarray(points, dtype=np.float64) - dipole.position
    distance_squared = np.sum(displacement * displacement, axis=-1) + softening_m**2
    distance = np.sqrt(distance_squared)
    direction = displacement / distance[..., None]
    projection = np.sum(direction * dipole.magnetic_moment, axis=-1)
    numerator = 3.0 * projection[..., None] * direction - dipole.magnetic_moment
    return (
        VACUUM_PERMEABILITY
        / FOUR_PI
        * numerator
        / (distance_squared * distance)[..., None]
    )


def moving_charge_field(
    points: np.ndarray, charge: PointCharge, softening_m: float = 1e-3
) -> np.ndarray:
    """Non-relativistic approximation B≈μ₀q(v×r)/(4πr³)."""
    displacement = np.asarray(points, dtype=np.float64) - charge.position
    distance_squared = np.sum(displacement * displacement, axis=-1) + softening_m**2
    return (
        VACUUM_PERMEABILITY
        / FOUR_PI
        * charge.charge_coulomb
        * np.cross(charge.velocity, displacement)
        / (distance_squared**1.5)[..., None]
    )


def magnetic_field_at_points(
    points: np.ndarray,
    sources: Sequence[StraightWire | CurrentLoop | MagneticDipole],
    softening_m: float = 1e-3,
    loop_segments: int = 96,
) -> np.ndarray:
    """Superpose heterogeneous magnetic source fields."""
    values = np.asarray(points, dtype=np.float64)
    if values.shape[-1] != 3 or not np.all(np.isfinite(values)):
        raise ValueError("points debe tener shape (..., 3) y ser finito")
    result = np.zeros_like(values)
    for source in sources:
        if not source.visible:
            continue
        if isinstance(source, StraightWire):
            result += straight_wire_field(values, source, softening_m)
        elif isinstance(source, CurrentLoop):
            result += current_loop_field(values, source, loop_segments, softening_m)
        else:
            result += magnetic_dipole_field(values, source, softening_m)
    return result
