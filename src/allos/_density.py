"""Count-weighted Gaussian density on a common two-dimensional coordinate system."""

from numbers import Real

import numpy as np
from scipy import sparse
from scipy.ndimage import gaussian_filter
from scipy.spatial.distance import cdist

# Resolve one kernel standard deviation with ten pixels. Cap the grid before allocation.
_SIGMA = 10
_MAX_PIXELS = 4_000_000


def _positive(value, name):
    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not np.isfinite(value)
        or value <= 0
    ):
        raise ValueError(f"{name} must be a positive finite number.")
    return float(value)


def _grid(xy, weights, h):
    """Deposit mass bilinearly and evaluate the smoothed grid with the same weights."""
    step = h / _SIGMA
    position = (xy - xy.min(axis=0)) / step
    shape = np.floor(position.max(axis=0)) + 2
    if shape.prod() > _MAX_PIXELS:
        raise ValueError(
            "Density grid too large. Increase bandwidth or adjust, or check coordinate outliers."
        )
    nx, ny = shape.astype(int)
    corner = position.astype(np.int32)
    dx, dy = (position - corner).T
    # Four neighbouring vertices per point. The transpose distributes one count
    # across vertices, while the forward product interpolates back to the points.
    indices = (corner[:, 0] * ny + corner[:, 1])[:, None] + np.array(
        [0, 1, ny, ny + 1], dtype=np.int32
    )
    fractions = np.column_stack(((1 - dx) * (1 - dy), (1 - dx) * dy, dx * (1 - dy), dx * dy))
    interp = sparse.csr_matrix(
        (fractions.ravel(), indices.ravel(), np.arange(0, indices.size + 1, 4)),
        shape=(len(xy), nx * ny),
    )
    out = np.zeros_like(weights)
    for i, mass in enumerate(weights.T):
        if mass.any():
            grid = (interp.T @ mass).reshape(nx, ny)
            # Zero padding avoids reflecting artificial copies across the tissue edge.
            smooth = gaussian_filter(grid, _SIGMA, mode="constant", truncate=5)
            out[:, i] = interp @ smooth.ravel() / step**2
    return out


def weighted_density(xy, values, *, bandwidth=None, adjust=1.0):
    """Evaluate one unit-mass Gaussian KDE per transcript at the input observations.

    Each column uses the same isotropic bandwidth in coordinate units. The default
    uses the bivariate Scott factor times the RMS of the two sample standard
    deviations. Adjust multiplies either bandwidth. Zero-count columns return
    zeros. Large samples use a linearly binned approximation to the exact sum.
    """
    xy, values = np.asarray(xy), np.asarray(values)
    if (
        xy.ndim != 2
        or xy.shape[1] != 2
        or not len(xy)
        or xy.dtype.kind not in "iuf"
        or not np.isfinite(xy).all()
    ):
        raise ValueError("Provide two finite coordinates per observation.")
    if (
        values.ndim != 2
        or len(values) != len(xy)
        or values.dtype.kind not in "iuf"
        or not np.isfinite(values).all()
        or (values < 0).any()
    ):
        raise ValueError("Provide a matrix of finite nonnegative weights aligned to observations.")
    xy = xy.astype(float, copy=False)
    if bandwidth is None:
        if np.ptp(xy, axis=0).max() == 0:
            raise ValueError("Coincident coordinates require an explicit bandwidth.")
        bandwidth = np.sqrt(xy.var(axis=0, ddof=1).mean()) * len(xy) ** (-1 / 6)
    h = _positive(bandwidth, "bandwidth") * _positive(adjust, "adjust")
    limits = np.finfo(float)
    if not _SIGMA * np.sqrt(limits.tiny) <= h <= np.sqrt(limits.max / (2 * np.pi)):
        raise ValueError("The adjusted bandwidth is outside the supported numeric range.")
    total = values.sum(axis=0, dtype=float)
    weights = np.divide(values, total, out=np.zeros(values.shape), where=total > 0)
    if len(xy) <= 512:
        kernel = cdist(xy, xy, metric="sqeuclidean")
        kernel *= -0.5 / h**2
        np.exp(kernel, out=kernel)
        return kernel @ weights / (2 * np.pi * h**2)
    return _grid(xy, weights, h)
