"""Verify rendered transcript alignment, values and Scanpy interoperability."""

from io import BytesIO
from xml.etree import ElementTree

import anndata as ad
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

import allos as al

IDS = ["ENSMUST00000170241.7", "ENSMUST00000107851.9"]


@pytest.fixture
def section():
    pytest.importorskip("scanpy")
    data = al.datasets.mouse_spatial()
    existing = set(plt.get_fignums())
    yield data
    for number in set(plt.get_fignums()) - existing:
        plt.close(number)


def _order(points, xy):
    """Scanpy may draw low values first. Recover the input row for each plotted point."""
    index = {tuple(p): i for i, p in enumerate(xy)}
    order = np.array([index[tuple(p)] for p in points.get_offsets()])
    np.testing.assert_array_equal(np.sort(order), np.arange(len(xy)))
    return order


@pytest.mark.parametrize("layout", ["above", "left"])
@pytest.mark.parametrize("plot", [al.pl.isoform_embedding, al.pl.isoform_density])
def test_maps_after_reload(section, tmp_path, layout, plot):
    al.pp.annotate_transcripts(section, al.datasets.mouse_gtf())
    section.layers["umi"] = section.layers.pop("counts")
    section.X = None
    section.write_h5ad(tmp_path / "section.h5ad")
    data = ad.read_h5ad(tmp_path / "section.h5ad")
    before = data.copy()
    xy = before.obsm["spatial"]
    expected = before[:, IDS].layers["umi"].toarray().astype(float)
    options = {}
    if plot is al.pl.isoform_density:
        options["bandwidth"] = h = 2000
        squared = np.square(xy[:, None] - xy[None, :]).sum(axis=2)
        expected = np.exp(-squared / (2 * h**2)) @ (expected / expected.sum(axis=0))
        expected /= expected.max()
    fig = plot(
        data, "Clta", basis="spatial", layer="umi", layout=layout, transcripts=IDS, **options
    )
    tracks = [ax for ax in fig.axes if ax.get_label().startswith("structure-")]
    maps = [ax for ax in fig.axes if ax.get_label().startswith("map-")]
    assert len(tracks) == len(maps) == 2
    for dpi in (100, 144):
        fig.set_dpi(dpi)
        fig.canvas.draw()
        for i, (track, ax) in enumerate(zip(tracks, maps, strict=True)):
            assert IDS[i] in [t.get_text() for t in track.texts] and track.patches
            x, y = track.transData.transform((0.5, 0))
            if layout == "above":
                assert x == pytest.approx(ax.bbox.x0 + ax.bbox.width / 2, abs=0.5)
                assert track.bbox.y0 > ax.bbox.y1
            else:
                assert y == pytest.approx(ax.bbox.y0 + ax.bbox.height / 2, abs=0.5)
                assert track.bbox.x1 < ax.bbox.x0
            assert ax.yaxis_inverted() and ax.get_aspect() == 1
            dots = ax.collections[0]
            np.testing.assert_allclose(dots.get_array(), expected[_order(dots, xy), i])
            assert dots.get_clim() == pytest.approx((0, expected.max()))
    with mpl.rc_context({"svg.fonttype": "none"}):
        svg = BytesIO()
        fig.savefig(svg, format="svg")
    root = ElementTree.fromstring(svg.getvalue())
    assert root.findall(".//{*}text") and not root.findall(".//{*}image")
    assert data.X is None and (data.layers["umi"] != before.layers["umi"]).nnz == 0
    np.testing.assert_array_equal(data.obsm["spatial"], xy)
    pd.testing.assert_frame_equal(data.obs, before.obs)
    pd.testing.assert_frame_equal(data.varm["allos_transcripts"], before.varm["allos_transcripts"])


def test_umap_psi_coverage_mask_and_true_zero(section):
    xy = np.random.default_rng(42).normal(size=(section.n_obs, 2))
    section.obsm["X_umap"] = xy
    axes = al.pl.isoform_embedding(
        section, "Clta", metric="psi", min_gene_counts=2, cmap="viridis", show=False
    )
    assert len(axes) == 2
    axes[0].figure.canvas.draw()
    for ax, tid in zip(axes, IDS[::-1], strict=True):
        assert not ax.yaxis_inverted()
        dots = ax.collections[0]
        table = al.get.isoform_usage(section, "Clta", transcripts=tid).iloc[_order(dots, xy)]
        expected = table.psi.where(table.gene_count >= 2).to_numpy()
        np.testing.assert_allclose(np.ma.filled(dots.get_array(), np.nan), expected)
        colors = dots.get_facecolors()
        valid = np.isfinite(expected)
        assert (~valid).any() and (expected == 0).any()
        np.testing.assert_allclose(colors[valid], mpl.colormaps["viridis"](expected[valid]))
        grey = colors[~valid]
        assert (grey[:, 3] > 0).all() and np.ptp(grey[:, :3], axis=1).max() < 0.1


@pytest.mark.parametrize("plot", [al.pl.isoform_embedding, al.pl.isoform_density])
def test_caller_axes_and_invalid_requests(section, plot):
    fig, ax = plt.subplots()
    before = plt.get_fignums()
    result = plot(section, "Clta", basis="spatial", top_n=1, ax=ax, show=False, size=7)
    assert result is ax and IDS[1] in ax.get_title()
    assert not any(a.get_label().startswith("structure-") for a in fig.axes)
    assert ax.collections[0].get_sizes()[0] == 7
    for key, value in (("layout", "below"), ("size", -1), ("ax", ax), ("top_n", 0)):
        with pytest.raises(ValueError, match=key):
            plot(section, "Clta", basis="spatial", **{key: value})
    assert plt.get_fignums() == before


def test_all_transcripts_wrapped_without_models(section):
    axes = al.pl.isoform_embedding(
        section,
        "Clta",
        basis="spatial",
        top_n=None,
        metric="detection",
        transcript_data=al.io.read_gtf(al.datasets.mouse_gtf()),
        show_transcripts=False,
        show=False,
    )
    assert len(axes) == 5
    fig = axes[0].figure
    fig.canvas.draw()
    tracks = [ax for ax in fig.axes if ax.get_label().startswith("structure-")]
    ids = section.var_names[section.var.gene_symbol == "Clta"]
    for tid, track, ax in zip(ids, tracks, axes, strict=True):
        assert tid in [t.get_text() for t in track.texts] and not track.patches
        x = track.transData.transform((0.5, 0))[0]
        assert x == pytest.approx(ax.bbox.x0 + ax.bbox.width / 2, abs=0.5)
        dots = ax.collections[0]
        expected = section[:, tid].layers["counts"].toarray().ravel() > 0
        np.testing.assert_array_equal(
            dots.get_array(), expected[_order(dots, section.obsm["spatial"])]
        )


def test_shared_spatial_axes_keep_image_orientation(section):
    fig, axes = plt.subplots(1, 2, sharex=True, sharey=True)
    for tid, ax in zip(IDS, axes, strict=True):
        al.pl.isoform_embedding(section, "Clta", basis="spatial", transcripts=tid, ax=ax)
    fig.canvas.draw()
    assert all(ax.yaxis_inverted() for ax in axes)
    np.testing.assert_allclose(axes[0].axis(), axes[1].axis())


@pytest.mark.parametrize("layout", ["above", "left"])
def test_narrow_section_keeps_marker_edges_inside_map(section, layout):
    data = section[:2].copy()
    data.obsm["spatial"] = np.array([[0, 0], [1, 1000]])
    ax = al.pl.isoform_embedding(
        data, "Clta", basis="spatial", top_n=1, layout=layout, show=False, size=144
    )
    ax.figure.canvas.draw()
    dots = ax.collections[0]
    radius = np.sqrt(dots.get_sizes()[0]) * ax.figure.dpi / 144
    for x, y in ax.transData.transform(dots.get_offsets()):
        assert ax.bbox.x0 + radius <= x <= ax.bbox.x1 - radius
        assert ax.bbox.y0 + radius <= y <= ax.bbox.y1 - radius


def test_detection_key_and_rare_support(section):
    data = al.datasets.mouse_spatial(full_section=True)
    counts = data.layers["counts"].toarray()
    col = data.var_names.get_loc(IDS[0])
    counts[:, col] = 0
    counts[0, col] = 1
    data.layers["counts"] = counts
    fig = al.pl.isoform_embedding(
        data, "Clta", transcripts=IDS[0], basis="spatial", metric="detection"
    )
    fig.canvas.draw()
    track, ax, key = fig.axes
    assert "Detected in 1/2,560 spots (<1%)" in [t.get_text() for t in track.texts]
    legend = key.get_legend()
    assert [t.get_text() for t in legend.get_texts()] == ["Undetected", "Detected"]
    for value, handle in enumerate(legend.get_lines()):
        np.testing.assert_allclose(handle.get_color(), ax.collections[0].cmap(float(value)))


def test_psi_detection_fraction_excludes_unavailable_spots(section):
    data = section[:4].copy()
    counts = data.layers["counts"].toarray()
    counts[:] = 0
    counts[:3, data.var_names.get_indexer(IDS)] = [[0, 3], [2, 1], [1, 0]]
    data.layers["counts"] = counts
    for cutoff, expected in [(3, "Detected in 1/2 spots (50%)"), (4, "No eligible spots")]:
        fig = al.pl.isoform_embedding(
            data, "Clta", basis="spatial", transcripts=IDS[0], metric="psi", min_gene_counts=cutoff
        )
        fig.canvas.draw()
        track, ax, _ = fig.axes
        assert expected in [t.get_text() for t in track.texts]
        legend = fig.legends[0]
        assert "No estimate" in legend.get_texts()[0].get_text()
        grey = mpl.colors.to_rgba(legend.get_lines()[0].get_color())
        np.testing.assert_allclose(grey, ax.collections[0].cmap.get_bad())
        assert not np.allclose(grey, ax.collections[0].cmap(0.0))
