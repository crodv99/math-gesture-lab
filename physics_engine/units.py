"""Explicit unit conversions and rendering scale configuration."""

from __future__ import annotations

from dataclasses import dataclass

CHARGE_UNITS = {"nC": 1e-9, "µC": 1e-6, "uC": 1e-6, "mC": 1e-3, "C": 1.0}


def charge_to_coulomb(value: float, unit: str) -> float:
    """Convert a displayed charge to coulombs."""
    if unit not in CHARGE_UNITS:
        raise ValueError(f"Unidad de carga desconocida: {unit}")
    return float(value) * CHARGE_UNITS[unit]


def charge_from_coulomb(value: float, unit: str) -> float:
    """Convert coulombs to a selected display unit."""
    if unit not in CHARGE_UNITS:
        raise ValueError(f"Unidad de carga desconocida: {unit}")
    return float(value) / CHARGE_UNITS[unit]


@dataclass(frozen=True)
class PhysicsScale:
    """Keep physical values separate from OpenGL visual lengths."""

    meters_per_scene_unit: float = 1.0
    arrow_visual_scale: float = 0.9
    potential_visual_scale: float = 1.2
    max_display_magnitude: float = 1e7
    softening_m: float = 0.015
    charge_radius_scene: float = 0.04

    def meters_to_scene(self, value: float) -> float:
        return value / self.meters_per_scene_unit

    def scene_to_meters(self, value: float) -> float:
        return value * self.meters_per_scene_unit
