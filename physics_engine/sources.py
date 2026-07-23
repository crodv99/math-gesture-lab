"""Physical source models with validated NumPy vectors."""

from __future__ import annotations

from dataclasses import dataclass, field
from uuid import uuid4

import numpy as np


def _id() -> str:
    return uuid4().hex


def _vector3(value: np.ndarray, name: str) -> np.ndarray:
    result = np.asarray(value, dtype=np.float64).copy()
    if result.shape != (3,) or not np.all(np.isfinite(result)):
        raise ValueError(f"{name} debe tener shape (3,) y valores finitos")
    return result


def _unit_vector(value: np.ndarray, name: str) -> np.ndarray:
    result = _vector3(value, name)
    norm = float(np.linalg.norm(result))
    if norm <= 1e-12:
        raise ValueError(f"{name} no puede ser un vector nulo")
    return result / norm


@dataclass
class PointCharge:
    """A point charge whose physical state is stored in SI units."""

    position: np.ndarray
    charge_coulomb: float
    mass_kg: float = 1e-6
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(3))
    fixed: bool = False
    visible: bool = True
    selected_by_hand: str | None = None
    id: str = field(default_factory=_id)

    def __post_init__(self) -> None:
        self.position = _vector3(self.position, "position")
        self.velocity = _vector3(self.velocity, "velocity")
        self.charge_coulomb = float(self.charge_coulomb)
        self.mass_kg = float(self.mass_kg)
        if not np.isfinite(self.charge_coulomb):
            raise ValueError("charge_coulomb debe ser finita")
        if not np.isfinite(self.mass_kg) or self.mass_kg <= 0:
            raise ValueError("mass_kg debe ser mayor que cero")


@dataclass
class StraightWire:
    """Infinite straight conductor represented by origin and direction."""

    origin: np.ndarray
    direction: np.ndarray
    current_ampere: float
    visible: bool = True
    id: str = field(default_factory=_id)

    def __post_init__(self) -> None:
        self.origin = _vector3(self.origin, "origin")
        self.direction = _unit_vector(self.direction, "direction")
        self.current_ampere = float(self.current_ampere)
        if not np.isfinite(self.current_ampere):
            raise ValueError("current_ampere debe ser finita")


@dataclass
class CurrentLoop:
    """Circular current loop in an arbitrarily oriented plane."""

    center: np.ndarray
    normal: np.ndarray
    radius_m: float
    current_ampere: float
    visible: bool = True
    id: str = field(default_factory=_id)

    def __post_init__(self) -> None:
        self.center = _vector3(self.center, "center")
        self.normal = _unit_vector(self.normal, "normal")
        self.radius_m = float(self.radius_m)
        self.current_ampere = float(self.current_ampere)
        if self.radius_m <= 0 or not np.isfinite(self.radius_m):
            raise ValueError("radius_m debe ser mayor que cero")
        if not np.isfinite(self.current_ampere):
            raise ValueError("current_ampere debe ser finita")


@dataclass
class MagneticDipole:
    """Ideal magnetic dipole with moment in A·m²."""

    position: np.ndarray
    magnetic_moment: np.ndarray
    visible: bool = True
    id: str = field(default_factory=_id)

    def __post_init__(self) -> None:
        self.position = _vector3(self.position, "position")
        self.magnetic_moment = _vector3(self.magnetic_moment, "magnetic_moment")
