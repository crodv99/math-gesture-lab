"""Editable presets and validated JSON scenario serialization."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from physics_engine.sources import (
    CurrentLoop,
    MagneticDipole,
    PointCharge,
    StraightWire,
)


def electric_scenario(name: str) -> list[PointCharge]:
    """Create a fresh electric preset with microcoulomb-scale charges."""
    q = 1e-6
    presets: dict[str, list[tuple[tuple[float, float, float], float]]] = {
        "Carga positiva": [((0.0, 0.0, 0.0), q)],
        "Carga negativa": [((0.0, 0.0, 0.0), -q)],
        "Dipolo": [((-0.18, 0.0, 0.0), q), ((0.18, 0.0, 0.0), -q)],
        "Dos positivas": [((-0.18, 0.0, 0.0), q), ((0.18, 0.0, 0.0), q)],
        "Dos negativas": [((-0.18, 0.0, 0.0), -q), ((0.18, 0.0, 0.0), -q)],
        "Cuadrupolo": [
            ((-0.18, -0.18, 0.0), q),
            ((0.18, -0.18, 0.0), -q),
            ((0.18, 0.18, 0.0), q),
            ((-0.18, 0.18, 0.0), -q),
        ],
        "Tres cargas": [
            ((-0.2, 0.0, 0.0), q),
            ((0.2, 0.0, 0.0), q),
            ((0.0, 0.22, 0.0), -q),
        ],
        "Vacío editable": [],
    }
    if name not in presets:
        raise ValueError(f"Escenario desconocido: {name}")
    return [
        PointCharge(np.asarray(position), value) for position, value in presets[name]
    ]


def source_to_dict(
    source: PointCharge | StraightWire | CurrentLoop | MagneticDipole,
) -> dict[str, Any]:
    """Convert one known source type to JSON-safe primitives."""
    if isinstance(source, PointCharge):
        return {
            "type": "point_charge",
            "id": source.id,
            "position": source.position.tolist(),
            "charge_coulomb": source.charge_coulomb,
            "mass_kg": source.mass_kg,
            "velocity": source.velocity.tolist(),
            "fixed": source.fixed,
            "visible": source.visible,
        }
    if isinstance(source, StraightWire):
        return {
            "type": "straight_wire",
            "id": source.id,
            "origin": source.origin.tolist(),
            "direction": source.direction.tolist(),
            "current_ampere": source.current_ampere,
            "visible": source.visible,
        }
    if isinstance(source, CurrentLoop):
        return {
            "type": "current_loop",
            "id": source.id,
            "center": source.center.tolist(),
            "normal": source.normal.tolist(),
            "radius_m": source.radius_m,
            "current_ampere": source.current_ampere,
            "visible": source.visible,
        }
    return {
        "type": "magnetic_dipole",
        "id": source.id,
        "position": source.position.tolist(),
        "magnetic_moment": source.magnetic_moment.tolist(),
        "visible": source.visible,
    }


def source_from_dict(
    data: dict[str, Any],
) -> PointCharge | StraightWire | CurrentLoop | MagneticDipole:
    """Validate and construct a source without executing JSON content."""
    source_type = data.get("type")
    common = {"id": str(data["id"]), "visible": bool(data.get("visible", True))}
    if source_type == "point_charge":
        return PointCharge(
            position=np.asarray(data["position"]),
            charge_coulomb=float(data["charge_coulomb"]),
            mass_kg=float(data["mass_kg"]),
            velocity=np.asarray(data["velocity"]),
            fixed=bool(data.get("fixed", False)),
            **common,
        )
    if source_type == "straight_wire":
        return StraightWire(
            origin=np.asarray(data["origin"]),
            direction=np.asarray(data["direction"]),
            current_ampere=float(data["current_ampere"]),
            **common,
        )
    if source_type == "current_loop":
        return CurrentLoop(
            center=np.asarray(data["center"]),
            normal=np.asarray(data["normal"]),
            radius_m=float(data["radius_m"]),
            current_ampere=float(data["current_ampere"]),
            **common,
        )
    if source_type == "magnetic_dipole":
        return MagneticDipole(
            position=np.asarray(data["position"]),
            magnetic_moment=np.asarray(data["magnetic_moment"]),
            **common,
        )
    raise ValueError(f"Tipo de fuente no permitido: {source_type}")


def save_scenario(path: str | Path, state: dict[str, Any]) -> None:
    """Write a versioned scenario as UTF-8 JSON."""
    Path(path).write_text(
        json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def load_scenario(path: str | Path) -> dict[str, Any]:
    """Load and minimally validate a scenario object."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("version") != 1:
        raise ValueError("JSON de escenario inválido o versión no compatible")
    if not isinstance(data.get("sources"), list):
        raise ValueError("El escenario debe contener una lista sources")
    return data
