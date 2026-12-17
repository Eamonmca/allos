"""A shared piecewise-linear genomic axis for transcript models and read tracks."""

from numbers import Real

import numpy as np


def validate_scale(intron_scale):
    """Validate the public option even when no annotation is available."""
    if isinstance(intron_scale, str) and intron_scale == "auto":
        return
    if (
        isinstance(intron_scale, bool)
        or not isinstance(intron_scale, Real)
        or not 0 < intron_scale <= 1
    ):
        raise ValueError(
            "intron_scale must be 'auto' or a number greater than zero and at most one."
        )


def _adaptive_steps(lengths, exonic):
    """Keep short exons visible while limiting the space occupied by long intervals."""
    # Use the median exonic interval as the local unit. The soft cap leaves
    # short intervals near their original widths, even in megabase loci.
    cap = np.median(lengths[exonic]) * np.where(exonic, 4.0, 1.5)
    widths = lengths * np.where(exonic, 1.0, 0.08)
    widths /= np.hypot(1, widths / cap)

    # Reserve 2.4% per exon segment and 1.5% per gap. On crowded tracks
    # shrink both minima together so at least 30% still encodes length.
    minimum = np.where(exonic, 0.024, 0.015)
    minimum *= min(1, 0.7 / minimum.sum())
    extra = np.maximum(widths / widths.sum() - minimum, 0)
    return minimum + extra * ((1 - minimum.sum()) / extra.sum())


def _segments(models, padding):
    """Split at every exon boundary and count exonic paths on each interval."""
    exons = np.concatenate([model["exons"] for model in models.values()])
    boundaries = exons.ravel()
    if padding:
        boundaries = np.r_[boundaries, max(0, exons.min() - padding), exons.max() + padding]
    ends, inverse = np.unique(boundaries, return_inverse=True)
    starts, stops = inverse[: exons.size].reshape(-1, 2).T
    depth = np.bincount(starts, minlength=len(ends)) - np.bincount(stops, minlength=len(ends))
    return ends, depth.cumsum()[:-1]


def _extensions(models, depth):
    # An internal change must have shared exonic sequence on both sides.
    # This excludes isolated alternative starts, ends and disjoint models.
    shared = np.flatnonzero(depth == len(models))
    if len(shared) < 2:
        return []
    middle = depth[shared[0] : shared[-1]]
    if not ((middle > 0) & (middle < len(models))).any():
        return []

    # Only shorten extensions of the same terminal exon. Preserve different
    # first or last exons with distinct splice sites, on either strand.
    paths = [model["exons"] for model in models.values()]
    starts, left_inner = np.array([path[0] for path in paths]).T
    right_inner, stops = np.array([path[-1] for path in paths]).T
    spans = []
    if np.ptp(starts) and not np.ptp(left_inner):
        spans.append((int(starts.min()), int(starts.max())))
    if np.ptp(stops) and not np.ptp(right_inner):
        spans.append((int(stops.min()), int(stops.max())))
    return spans


def secondary_ends(models):
    """Return terminal extensions to de-emphasise alongside internal splicing.

    Intervals are zero-based, half-open and ordered by genomic position.
    """
    if len(models) < 2:
        return []
    return _extensions(models, _segments(models, 0)[1])


def _scale(models, *, intron_scale="auto", padding=0):
    """Map all exon boundaries to one axis, treating retained introns as exonic.

    Interpolate genomic positions with ``np.interp(positions, *_scale(models))``.
    A numeric factor keeps exonic distances linear and scales only shared gaps.
    """
    ends, depth = _segments(models, padding)
    exonic = depth > 0
    lengths = np.diff(ends)
    if intron_scale == "auto":
        steps = _adaptive_steps(lengths, exonic)
        if spans := _extensions(models, depth):
            # Keep 30% of each extension's width (normally at least 0.72%),
            # capped at 5% per end even when several transcripts end there.
            body = np.ones(len(steps), dtype=bool)
            for lo, hi in spans:
                i, j = ends.searchsorted([lo, hi])
                steps[i:j] *= min(0.3, 0.05 / steps[i:j].sum())
                body[i:j] = False
            steps[body] *= (1 - steps[~body].sum()) / steps[body].sum()
    else:
        steps = lengths * np.where(exonic, 1, intron_scale)
    x = np.r_[0, steps.cumsum()]
    return ends, x / x[-1]
