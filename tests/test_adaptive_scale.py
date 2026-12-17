"""Check feature visibility and coordinate alignment on the shared genomic axis."""

import numpy as np
import pytest

from allos.pl._scale import _scale, secondary_ends, validate_scale


def _models(*rows):
    return {i: {"exons": np.asarray(exons)} for i, exons in enumerate(rows)}


@pytest.mark.parametrize("factor", [0, 0.08, 0.3, 1])
def test_numeric_scale_preserves_retained_introns_and_padding(factor):
    models = _models([(5, 15), (30, 45), (90, 150)], [(5, 45), (90, 120)])
    ends, x = _scale(models, intron_scale=factor, padding=10)
    np.testing.assert_array_equal(ends, [0, 5, 15, 30, 45, 90, 120, 150, 160])
    steps = [5 * factor, 10, 15, 15, 45 * factor, 30, 30, 10 * factor]
    expected = np.r_[0, np.cumsum(steps)]
    np.testing.assert_array_equal(x, expected / expected[-1])


def test_chchd3_microexon_and_alternative_boundaries():
    # GENCODE M18 Chchd3, ENSMUST00000066379.10 and ENSMUST00000127666.7.
    left = [(32852144, 32852215), (32892291, 32892375)]
    right = [(32968200, 32968318), (33008482, 33008564), (33049336, 33049424)]
    cassette = (32893391, 32893406)
    models = _models(
        [(32792216, 32792926), (32803889, 32804025), *left, *right, (33059999, 33060260)],
        [(32803987, 32804025), *left, cassette, *right, (33059999, 33060237)],
    )
    ends, x = _scale(models)
    assert np.diff(np.interp(cassette, ends, x)).item() >= 0.02
    # Only the 23-base extension of the shared right exon is secondary.
    assert secondary_ends(models) == [(33060237, 33060260)]
    assert np.diff(x)[:-1].min() >= 0.014
    assert np.diff(x)[-1] >= 0.007
    assert np.diff(x).max() < 0.2
    # Transcript order and repeat observations cannot change the coordinates.
    other = _scale({1: models[1], 0: models[0], 2: models[1]})
    np.testing.assert_array_equal(ends, other[0])
    np.testing.assert_array_equal(x, other[1])


def test_snap25_keeps_both_terminal_shifts_smaller_than_the_internal_pair():
    # Snap25 in the spatial panel, ENSMUST00000028727.10 and ENSMUST00000110098.3.
    left = [(136756067, 136756201), (136758310, 136758352), (136763572, 136763621)]
    right = [(136773894, 136774020), (136777335, 136777480)]
    a = (136770056, 136770174)
    b = (136769742, 136769860)
    models = _models(
        [(136713452, 136713600), *left, a, *right, (136781074, 136782428)],
        [(136713477, 136713600), *left, b, *right, (136781074, 136781351)],
    )
    spans = secondary_ends(models)
    assert spans == [(136713452, 136713477), (136781351, 136782428)]
    scale = _scale(models)
    short, long, first, second = np.diff(np.interp([*spans, a, b], *scale), axis=1).ravel()
    assert 0.007 <= short < long <= 0.050001
    assert first + second > long
    assert first == pytest.approx(second)


@pytest.mark.parametrize(
    "models",
    [
        {},
        _models([(5, 80)]),
        _models([(1, 80)], [(2, 1000)]),
        _models([(10, 70), (90, 150)], [(30, 70), (90, 1000)]),
        _models([(10, 70), (90, 150)], [(30, 70), (200, 300)]),
        _models([(1, 5), (10, 35)], [(40, 50), (60, 90)]),
        _models([(1, 5), (20, 40), (50, 90)], [(6, 12), (20, 40), (50, 90)]),
    ],
)
def test_no_secondary_ends_without_an_internal_change(models):
    assert secondary_ends(models) == []


def test_sole_terminal_shift_stays_prominent_and_numeric_coordinates_remain_linear():
    row = [(10, 80), (100, 200)]
    models = _models(row, [(10, 80), (100, 10000)])
    _, x = _scale(models)
    assert np.diff(x)[-1] > 0.3
    models[2] = {"exons": np.array([(10, 80), (85, 90), (100, 500)])}
    assert secondary_ends(models) == [(200, 10000)]
    ends, x = _scale(models, padding=5)
    assert np.diff(np.interp([200, 10000], ends, x)).item() == pytest.approx(0.05)
    assert np.diff(x).min() > 0
    _, linear = _scale(models, intron_scale=1, padding=5)
    np.testing.assert_allclose(linear, (ends - ends[0]) / np.ptp(ends))


def test_auto_spreads_dense_giant_locus_and_separates_adjacent_splice_sites():
    starts = np.arange(250) * 10000
    widths = np.resize([1, 17, 100, 9999], len(starts))
    ends, x = _scale(_models(np.column_stack((starts, starts + widths))))
    assert len(ends) == 500
    assert x[0] == 0 and x[-1] == 1
    steps = np.diff(x)
    assert steps.min() > 0.4 / len(steps)
    assert steps.max() < 4 / len(steps)
    assert steps[0] < steps[4] < steps[6]


def test_auto_handles_retention_and_compact_loci():
    models = _models([(10, 110), (1110, 1210)], [(10, 1210)])
    _, x = _scale(models)
    assert np.diff(x)[1] > 0.5
    # An ordinary gap keeps approximately the historical 0.08 factor.
    ends, x = _scale(_models([(10, 110), (1110, 1210)]))
    np.testing.assert_allclose(x, [0, 100 / 280, 180 / 280, 1], atol=0.02)
    sites = [10, 60, 110, 610, 1110, 1210]
    np.testing.assert_allclose(np.interp(np.interp(sites, ends, x), x, ends), sites)


@pytest.mark.parametrize("value", ["auto", 1, 0.3, np.float32(0.5)])
def test_public_scale_accepts_valid_options(value):
    validate_scale(value)


@pytest.mark.parametrize("value", [True, None, "linear", "0.5", 0, -1, 1.01, np.inf, np.nan, []])
def test_public_scale_rejects_invalid_options(value):
    with pytest.raises(ValueError, match="intron_scale"):
        validate_scale(value)
