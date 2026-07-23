"""SI-based electric and magnetic simulation primitives."""

from physics_engine.dynamics import DynamicsConfig, SimulationMode, step_charges
from physics_engine.electric_field import (
    electric_field_at_points,
    electric_potential_at_points,
    electric_potential_energy,
    force_on_charges,
)
from physics_engine.magnetic_field import magnetic_field_at_points
from physics_engine.sources import (
    CurrentLoop,
    MagneticDipole,
    PointCharge,
    StraightWire,
)
from physics_engine.units import PhysicsScale

__all__ = [
    "CurrentLoop",
    "DynamicsConfig",
    "MagneticDipole",
    "PhysicsScale",
    "PointCharge",
    "SimulationMode",
    "StraightWire",
    "electric_field_at_points",
    "electric_potential_at_points",
    "electric_potential_energy",
    "force_on_charges",
    "magnetic_field_at_points",
    "step_charges",
]
