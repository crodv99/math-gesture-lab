"""Local RK4 integration for electric and magnetic field lines."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

from physics_engine.electric_field import electric_field_at_points
from physics_engine.sources import PointCharge


def fibonacci_sphere(count: int) -> np.ndarray:
    """Return approximately uniform unit-sphere seed directions."""
    indices = np.arange(count, dtype=np.float64)
    golden_angle = np.pi * (3.0 - np.sqrt(5.0))
    y = 1.0 - 2.0 * (indices + 0.5) / count
    radius = np.sqrt(np.maximum(0.0, 1.0 - y * y))
    return np.column_stack(
        (
            radius * np.cos(golden_angle * indices),
            y,
            radius * np.sin(golden_angle * indices),
        )
    )


def integrate_field_line(
    seed: np.ndarray,
    field_function: Callable[[np.ndarray], np.ndarray],
    bounds: tuple[np.ndarray, np.ndarray],
    step_size: float = 0.025,
    max_steps: int = 500,
    stop_points: np.ndarray | None = None,
    stop_radius: float = 0.035,
    direction: float = 1.0,
) -> np.ndarray:
    """Integrate a normalized field direction using fourth-order Runge-Kutta."""
    lower, upper = (np.asarray(bound, dtype=np.float64) for bound in bounds)
    current = np.asarray(seed, dtype=np.float64).copy()
    points = [current.copy()]

    def unit_field(position: np.ndarray) -> np.ndarray | None:
        value = np.asarray(field_function(position), dtype=np.float64)
        magnitude = float(np.linalg.norm(value))
        if not np.all(np.isfinite(value)) or magnitude < 1e-15:
            return None
        return direction * value / magnitude

    for _ in range(max_steps):
        k1 = unit_field(current)
        if k1 is None:
            break
        k2 = unit_field(current + 0.5 * step_size * k1)
        k3 = unit_field(current + 0.5 * step_size * (k2 if k2 is not None else k1))
        k4 = unit_field(current + step_size * (k3 if k3 is not None else k1))
        if k2 is None or k3 is None or k4 is None:
            break
        following = current + step_size * (k1 + 2 * k2 + 2 * k3 + k4) / 6.0
        if (
            not np.all(np.isfinite(following))
            or np.any(following < lower)
            or np.any(following > upper)
        ):
            break
        if stop_points is not None and np.any(
            np.linalg.norm(stop_points - following, axis=1) < stop_radius
        ):
            points.append(following)
            break
        points.append(following)
        current = following
    return np.asarray(points)


def electric_field_lines(
    charges: Sequence[PointCharge],
    bounds: tuple[np.ndarray, np.ndarray],
    seed_count: int = 24,
    max_steps: int = 400,
    softening_m: float = 0.01,
) -> list[np.ndarray]:
    """Trace lines from positive charges, or backwards from negative-only scenes."""
    if not 4 <= seed_count <= 256:
        raise ValueError("seed_count debe estar entre 4 y 256")
    if not charges:
        return []
    positive = [charge for charge in charges if charge.charge_coulomb > 0]
    sources = positive or [charge for charge in charges if charge.charge_coulomb < 0]
    sign = 1.0 if positive else -1.0
    directions = fibonacci_sphere(seed_count)
    stop_points = np.stack([charge.position for charge in charges])
    lines: list[np.ndarray] = []
    seeds_per_source = max(4, seed_count // max(1, len(sources)))
    for source in sources:
        radius = max(softening_m * 2.5, 0.025)
        for direction in directions[:seeds_per_source]:
            seed = source.position + radius * direction
            line = integrate_field_line(
                seed,
                lambda point: electric_field_at_points(point, charges, softening_m),
                bounds,
                max_steps=max_steps,
                stop_points=stop_points,
                stop_radius=radius * 0.8,
                direction=sign,
            )
            if len(line) > 2:
                lines.append(line)
    return lines
