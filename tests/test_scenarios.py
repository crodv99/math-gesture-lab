"""Safe scenario round-tripping and stale generation rejection."""

from pathlib import Path

import numpy as np

from physics_engine.jobs import GenerationTracker
from physics_engine.scenarios import (
    load_scenario,
    save_scenario,
    source_from_dict,
    source_to_dict,
)
from physics_engine.sources import CurrentLoop, PointCharge


def test_export_import_preserves_sources(tmp_path: Path) -> None:
    sources = [
        PointCharge(np.array([0.1, 0.2, 0.3]), -2e-6, 0.02),
        CurrentLoop(np.zeros(3), np.array([0.0, 0.0, 1.0]), 0.2, 4.0),
    ]
    state = {"version": 1, "sources": [source_to_dict(item) for item in sources]}
    path = tmp_path / "scenario.json"
    save_scenario(path, state)
    restored = [source_from_dict(item) for item in load_scenario(path)["sources"]]
    assert isinstance(restored[0], PointCharge)
    assert np.allclose(restored[0].position, sources[0].position)
    assert isinstance(restored[1], CurrentLoop)
    assert restored[1].radius_m == sources[1].radius_m


def test_stale_worker_generation_is_rejected() -> None:
    tracker = GenerationTracker()
    obsolete = tracker.next()
    current = tracker.next()
    assert not tracker.is_current(obsolete)
    assert tracker.is_current(current)
