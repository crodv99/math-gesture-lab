"""Tests for numerical surface generation."""

import numpy as np
import pytest

from math_engine.surface_generator import SurfaceGenerator


def test_mesh_has_requested_shape() -> None:
    data = SurfaceGenerator().generate(lambda x, y: x**2 - y**2, -2, 2, -3, 3, 50)
    assert data.x.shape == (50,)
    assert data.y.shape == (50,)
    assert data.z.shape == (50, 50)
    assert np.all(np.isfinite(data.z))


@pytest.mark.parametrize(
    ("limits", "message"),
    [
        ((1, 1, -1, 1), "xmin"),
        ((-1, 1, 2, 1), "ymin"),
        ((np.nan, 1, -1, 1), "finitos"),
    ],
)
def test_invalid_limits(limits: tuple[float, ...], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        SurfaceGenerator().generate(lambda x, y: x + y, *limits, 50)


def test_non_finite_values_are_cleaned() -> None:
    def singular(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        del y
        return np.where(x > 0, 1.0 / x, np.nan)

    data = SurfaceGenerator().generate(singular, -1, 1, -1, 1, 51)
    assert np.all(np.isfinite(data.z))


def test_completely_non_finite_result_is_rejected() -> None:
    with pytest.raises(ValueError, match="no tiene valores finitos"):
        SurfaceGenerator().generate(
            lambda x, y: np.full_like(x + y, np.nan), -1, 1, -1, 1, 20
        )


def test_resolution_range_is_validated() -> None:
    with pytest.raises(ValueError, match="resolución"):
        SurfaceGenerator().generate(lambda x, y: x + y, -1, 1, -1, 1, 5)
