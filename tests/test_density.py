"""Numerical checks for the shared count-weighted density estimator."""

import numpy as np
import pytest

from allos import _density
from allos._density import weighted_density


def test_linear_mass_normalization_and_bandwidth():
    # The second source has three counts, so it contributes three times the
    # weight of the first. Applying weights once per axis would give nine.
    xy = np.array([[0, 0], [3, 4], [3, 4]])
    counts = np.array([[1, 7, 0], [3, 21, 0], [0, 0, 0]])
    actual = weighted_density(xy, counts, bandwidth=1, adjust=2)
    tail = np.exp(-25 / 8)
    expected = np.array([1 + 3 * tail, 3 + tail, 3 + tail]) / (4 * 8 * np.pi)
    np.testing.assert_allclose(actual, np.column_stack((expected, expected, np.zeros(3))))
    np.testing.assert_allclose(weighted_density(xy + 11, counts, bandwidth=2), actual)


def test_scott_grid_matches_direct_density_including_edges(monkeypatch):
    def no_pairwise(*args, **kwargs):
        pytest.fail("A large embedding must not require a cell-by-cell matrix")

    monkeypatch.setattr(_density, "cdist", no_pairwise)
    rng = np.random.default_rng(42)
    xy = rng.normal(size=(1024, 2))
    values = np.zeros((len(xy), 3))
    values[:, 0] = rng.poisson(1, size=len(xy))
    values[xy[:, 0].argmin(), 1] = 4
    h = np.sqrt(np.var(xy, axis=0, ddof=1).mean()) * len(xy) ** (-1 / 6)
    result = weighted_density(xy, values)
    assert np.isfinite(result).all() and (result >= 0).all() and not result[:, 2].any()
    # Check the smooth map and a single point on the edge against exact Gaussian sums.
    for start in range(0, len(xy), 128):
        delta = (xy[start : start + 128, None] - xy) / h
        kernel = np.exp(-0.5 * (delta**2).sum(axis=-1)) / (2 * np.pi * h**2)
        expected = kernel @ values[:, :2] / values[:, :2].sum(axis=0)
        np.testing.assert_allclose(
            result[start : start + 128, :2], expected, atol=0.005 * result.max(), rtol=0
        )
    np.testing.assert_allclose(weighted_density(2 * xy, values), result / 4)


def test_coincident_or_collinear_coordinates():
    with pytest.raises(ValueError, match="bandwidth"):
        weighted_density([[0, 0]], [[1]])
    point = weighted_density([[0, 0]], [[1]], bandwidth=0.5)
    assert point[0, 0] == pytest.approx(2 / np.pi)
    assert np.isfinite(weighted_density([[3, 0], [3, 1]], [[0], [1]])).all()


@pytest.mark.parametrize("option", ["bandwidth", "adjust"])
@pytest.mark.parametrize("value", [False, 0, -1, np.inf, np.nan, 1e-250, [3]])
def test_invalid_smoothing(option, value):
    with pytest.raises(ValueError, match="bandwidth|adjust"):
        weighted_density([[1, 0], [2, 1]], [[1], [1]], **{option: value})


def test_invalid_data_and_oversized_grid():
    with pytest.raises(ValueError, match="coordinates"):
        weighted_density([[1, np.nan]], [[1]])
    for weights in ([[0]], [1, 2], [[-1], [2]], [[np.inf], [1]]):
        with pytest.raises(ValueError, match="weights"):
            weighted_density([[0, 1], [1, 0]], weights)
    with pytest.raises(ValueError, match="grid"):
        weighted_density(np.arange(2000).reshape(-1, 2), np.ones((1000, 1)), bandwidth=0.001)
