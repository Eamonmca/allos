"""Scientific and geometry regressions for atlas plot families."""

from io import BytesIO

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from scipy import sparse
from allos.atlas_plots import (
    expression_estimates,
    junction_fractions,
    plot_cell_psi,
    plot_coordinate_overview,
    plot_isoform_coordinates,
    plot_isoform_expression_bars,
    plot_junction_choice,
    plot_read_evidence,
    plot_usage_similarity,
)
from allos.composed_plots import PublicationStyle
from allos.transcript_plots import _exon_differences, _transcript_labels
from transcript_plot_gallery import synthetic, GROUPS, COLORS, CELL_TYPE


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def test_donor_cpm_uses_whole_library_and_transforms_after_aggregation():
    counts = sparse.csr_matrix([[2], [4], [6], [0], [0]])
    lib = [8, 12, 180, 400, 0]
    donors = np.array(["A", "A", "B", "C", "D"])
    pooled, points = expression_estimates(counts, lib, donors)
    expected = np.array([300000, 1e6 * 6 / 180, 0])
    np.testing.assert_allclose(points[:, 0], expected)
    np.testing.assert_allclose(pooled, 1e6 * 12 / 600)
    mean, points = expression_estimates(counts, lib, donors, "log2(CPM + 1)", True)
    np.testing.assert_allclose(mean, np.log2(1 + expected.mean()))
    np.testing.assert_allclose(points[:, 0], np.log2(1 + expected))
    assert np.isnan(expression_estimates([[0]], [0], np.array(["A"]))[0][0])


@pytest.mark.parametrize("layout", ["Pooled", "Grouped", "Facets"])
def test_expression_bar_rows_and_units(tmp_path, layout):
    a, td, ids = synthetic(tmp_path, n=3)
    libs = np.asarray(a.X.sum(axis=1)).ravel()
    fig, selected, groups, estimates = plot_isoform_expression_bars(
        a,
        td,
        "G",
        ids,
        library_counts=libs,
        donor_col="sample",
        group_col=CELL_TYPE,
        groups=GROUPS[:2],
        layout=layout,
        unit="log2(CPM + 1)",
        show_donors=True,
        group_colors=COLORS,
    )
    fig.canvas.draw()
    diagram = next(ax for ax in fig.axes if ax.get_label() == "transcripts")
    axes = (
        [ax for ax in fig.axes if ax.get_label().startswith("facet-")]
        if layout == "Facets"
        else [next(ax for ax in fig.axes if ax.get_label() == "transcript-panel")]
    )
    for ax in axes:
        for i in range(len(ids)):
            np.testing.assert_allclose(
                ax.transData.transform((0, i))[1], diagram.transData.transform((0, -0.45 * i))[1]
            )
    assert len(estimates) == len(groups) and selected == ids


def test_single_cell_psi_uses_unshown_isoforms_and_never_ranks_uncovered_cells(tmp_path):
    a, td, ids = synthetic(tmp_path, n=3)
    full = a.X.toarray()[:, :3]
    _, _, _, blocks = plot_cell_psi(
        a, td, "G", ids[:1], group_col=CELL_TYPE, groups=GROUPS, group_colors=COLORS, cells_per_group=48
    )
    for name, block in zip(GROUPS, blocks):
        x = full[a.obs[CELL_TYPE].eq(name)]
        x = x[x.sum(1) > 0]
        np.testing.assert_allclose(block[0], np.sort(x[:, 0] / x.sum(1)))


@pytest.mark.parametrize("mode", ["Expression", "Density"])
def test_coordinate_psis_are_normalized_and_row_maps_share_limits(tmp_path, mode):
    a, td, ids = synthetic(tmp_path, n=3)
    rng = np.random.default_rng(128)
    a.obsm["X_umap"] = rng.normal(size=(a.n_obs, 2))
    fig, _, _, norm = plot_isoform_coordinates(a, td, "G", ids[:2], mode=mode, measure="PSI")
    panels = [ax for ax in fig.axes if ax.get_label().startswith("map-")]
    assert len(panels) == 2 and (norm.vmin, norm.vmax) == (0, 1)
    assert panels[0].get_xlim() == panels[1].get_xlim()
    if mode == "Expression":
        x = a.X.toarray()[:, :3]
        positive = x[:, 0] > 0
        np.testing.assert_allclose(
            np.sort(panels[0].collections[-1].get_array()), np.sort(x[positive, 0] / x[positive].sum(1))
        )


def test_local_splice_usage_preserves_outside_partners_and_missing_support():
    t = {
        "A": {"site_junctions": {(100, 160): 5, (100, 180): 3, (100, 500): 2}},
        "B": {"site_junctions": {(100, 160): 4, (100, 180): 1}},
        "C": {"site_junctions": {(100, 180): 10}},
    }
    f = junction_fractions(t, (90, 200))
    assert list(f.index) == [("left", 100, 100, 160), ("left", 100, 100, 180)]
    np.testing.assert_allclose(f.to_numpy(), [[0.5, np.nan, 0], [0.3, np.nan, 1]], equal_nan=True)


def test_similarity_uses_jointly_observed_isoforms():
    profiles = pd.DataFrame([[1, 2, 3, np.nan], [0, 2, 4, 50], [4, 2, 1, 1]], index=["A", "B", "C"])
    fig, s = plot_usage_similarity(profiles, clustered=True)
    fig.canvas.draw()
    assert fig.axes[1].xaxis.label.get_window_extent().x1 < fig.bbox.x1
    assert s.loc["A", "C"] == pytest.approx(-1)
    assert s.loc["A", "B"] == pytest.approx(1)
    from allos.atlas_plots import usage_similarity_matrix

    cached = usage_similarity_matrix(profiles)
    _, reordered = plot_usage_similarity(cached, clustered=True, precomputed=True)
    pd.testing.assert_frame_equal(reordered, s)
    with pytest.raises(ValueError, match="symmetric"):
        plot_usage_similarity(profiles, precomputed=True)


def test_difference_highlighting_uses_exonic_coverage_once_per_transcript():
    a = [(20, 10), (10, 20), (17, 26), (31, 40)]
    b = [(15, 24), (30, 40)]
    c = [(15, 28), (30, 40)]
    assert _exon_differences([a, b, c]) == [[(10, 15), (24, 26)], [(30, 31)], [(24, 28), (30, 31)]]
    assert _exon_differences([a, a]) == [[], []]
    assert _exon_differences([a]) == [[]]
    assert _transcript_labels(["ENSMUST123.1", "ENSMUST123.2", "PB.10.104", "ENSMUST456.8"]) == [
        "ENSMUST123.1",
        "ENSMUST123.2",
        "PB.10.104",
        "ENSMUST456",
    ]


@pytest.mark.parametrize("mode", ["Expression", "Density"])
def test_map_layout_does_not_change_observations_or_psi(tmp_path, mode):
    a, td, ids = synthetic(tmp_path, n=3, strand="-")
    # Two distant bins give known local means with no cross-bin smoothing.
    xy = np.repeat([[2.0, 4.0], [6.0, 8.0]], [24, 24], axis=0)
    xy[-1] = np.nan
    a.obsm["spatial"] = xy
    counts = a.X.toarray()[:-1, :3]
    totals = counts.sum(axis=1)
    psi = counts[totals > 0, 0] / totals[totals > 0]
    if mode == "Density":
        expected = []
        for loc in (2, 6):
            use = (xy[:-1, 0] == loc) & (totals > 0)
            expected.extend([np.mean(counts[use, 0] / totals[use])] * np.count_nonzero(xy[:, 0] == loc))
    else:
        expected = np.sort(psi[psi > 0])
    for layout, highlight in [("right", None), ("right", "differences"), ("strips", "differences")]:
        fig, _, _, norm = plot_isoform_coordinates(
            a,
            td,
            "G",
            ids[:2],
            basis="spatial",
            measure="PSI",
            mode=mode,
            flip_y=True,
            layout=layout,
            highlight=highlight,
        )
        ax = next(ax for ax in fig.axes if ax.get_label() == "map-0-0")
        np.testing.assert_allclose(ax.collections[-1].get_array(), expected)
        assert ax.yaxis_inverted() and (norm.vmin, norm.vmax) == (0, 1)
        patches = [
            p
            for axis in fig.axes
            for p in axis.patches
            if (p.get_gid() or "").startswith("exon-difference--")
        ]
        assert bool(patches) == bool(highlight)
        assert all(p.get_clip_path() is not None for p in patches)


@pytest.mark.parametrize("n, rows", [(4, [2, 2]), (5, [3, 2]), (7, [3, 2, 2])])
def test_strips_wrap_and_center_short_rows_without_changing_map_size(tmp_path, n, rows):
    a, td, ids = synthetic(tmp_path, n=n)
    a.obsm["X_umap"] = np.random.default_rng(42).normal(size=(a.n_obs, 2))
    fig, *_ = plot_isoform_coordinates(a, td, "G", ids, layout="strips")
    fig.canvas.draw()
    panels = [ax.get_position() for ax in fig.axes if ax.get_label().startswith("map-")]
    assert len(panels) == n
    np.testing.assert_allclose([p.width for p in panels], panels[0].width)
    np.testing.assert_allclose([p.height for p in panels], panels[0].height)
    centers = []
    for y in sorted({round(p.y0, 6) for p in panels}, reverse=True):
        line = [p for p in panels if round(p.y0, 6) == y]
        assert len(line) == rows[len(centers)]
        centers.append((line[0].x0 + line[-1].x1) / 2)
    np.testing.assert_allclose(centers, centers[0])
    assert len(centers) == len(rows)


def test_shared_strip_per_transcript_with_editable_labels(tmp_path):
    a, td, ids = synthetic(tmp_path, n=2)
    a.obsm["X_umap"] = np.random.default_rng(42).normal(size=(a.n_obs, 2))
    fig, *_ = plot_isoform_coordinates(
        a,
        td,
        "G",
        ids,
        groups=GROUPS[:3],
        group_col=CELL_TYPE,
        layout="strips",
        publication=PublicationStyle(8.7, 5, font_family="DejaVu Serif", highlight_differences=True),
    )
    assert sum(ax.get_label().startswith("structure-") for ax in fig.axes) == 2
    assert sum(ax.get_label().startswith("map-") for ax in fig.axes) == 6
    assert [t.get_text() for t in fig.texts if t.get_rotation() == 30] == list(GROUPS[:3])
    buf = BytesIO()
    fig.savefig(buf, format="svg")
    svg = buf.getvalue().decode()
    assert "<text" in svg and "PB.10.104" in svg and "exon-difference--" in svg


@pytest.mark.parametrize("layout", ["right", "strips"])
def test_pair_uses_one_combined_map_with_two_models(tmp_path, layout):
    a, td, ids = synthetic(tmp_path, n=2)
    a.obsm["X_umap"] = np.random.default_rng(1).normal(size=(a.n_obs, 2))
    fig = plot_coordinate_overview(
        a,
        transcripts=ids,
        transcript_data=td,
        layout=layout,
        highlight="differences",
        publication=PublicationStyle.aligned(2),
    )
    fig.canvas.draw()
    assert fig.legends[0].get_window_extent().x1 < fig.bbox.x1
    (panel,) = [ax for ax in fig.axes if ax.get_label().startswith("map-")]
    positives = a.X.toarray()[:, :2] > 0
    classes = positives[:, 0] + 2 * positives[:, 1]
    assert [len(c.get_offsets()) for c in panel.collections] == np.bincount(classes, minlength=4).tolist()
    assert [t.get_text() for t in fig.legends[0].get_texts()] == [
        "Neither",
        *_transcript_labels(ids),
        "Both",
    ]
    assert [
        t.get_text() for ax in fig.axes for t in ax.texts if (t.get_gid() or "").startswith("transcript-id--")
    ] == _transcript_labels(ids)


def test_junction_views_share_marker_identity_and_scales():
    tracks = {}
    for name, group, donor, counts in [("a", "A", "D1", (8, 2)), ("b", "B", "D2", (6, 4))]:
        edges = dict(zip([(100, 160), (100, 180)], counts))
        tracks[name] = dict(cell_type=group, donor=donor, junctions=edges, site_junctions=edges)
    for points in (False, True):
        mode = "Junction replicates" if points else "Junction heatmap"
        counts = plot_read_evidence("G", "chr1", (90, 200), tracks, mode, exons={"t": [(90, 100)]})
        usage = plot_junction_choice(tracks, (90, 200), "chr1", "G", donors=points)
        for fig in (counts, usage):
            fig.canvas.draw()
            assert fig.axes[0].get_title(loc="left") == "G"
        if points:
            for a, b in zip(counts.axes[0].collections, usage.axes[0].collections):
                np.testing.assert_array_equal(a.get_facecolors(), b.get_facecolors())
                np.testing.assert_array_equal(a.get_paths()[0].vertices, b.get_paths()[0].vertices)
        else:
            for fig in (counts, usage):
                assert fig.axes[1].get_position().x0 > fig.axes[0].get_position().x1
                assert fig.axes[1].xaxis.label.get_window_extent().x1 < fig.bbox.x1
                assert all(t.get_rotation() == 30 for t in fig.axes[0].get_xticklabels())
            assert usage.axes[0].images[0].get_clim() == (0, 1)


@pytest.mark.parametrize("layout", ["strips", "right"])
def test_umap_and_spatial_share_true_aspect_and_aligned_frames(tmp_path, layout):
    a, td, ids = synthetic(tmp_path, n=2)
    xy = np.random.default_rng(413).normal(size=(a.n_obs, 2))
    dimensions = []
    for basis, positions, reverse in (("X_umap", xy, False), ("spatial", xy * (2, 5), True)):
        a.obsm[basis] = positions
        fig, _, groups, _ = plot_isoform_coordinates(
            a, td, "G", ids, basis=basis, layout=layout, flip_y=reverse
        )
        fig.canvas.draw()
        panels = [ax for ax in fig.axes if ax.get_label().startswith("map-")]
        assert len(panels) == 2 and groups == ["All"]
        for i, ax in enumerate(panels):
            assert all(spine.get_visible() for spine in ax.spines.values()) and ax.axison
            assert not len(ax.get_xticks()) and not len(ax.get_yticks())
            assert ax.yaxis_inverted() == reverse
            assert sum(len(c.get_offsets()) for c in ax.collections) == a.n_obs
            np.testing.assert_allclose(
                np.abs(ax.transData.get_matrix().diagonal()[:2]), abs(ax.transData.get_matrix()[0, 0])
            )
            dimensions.append(ax.get_window_extent().size)
            if layout == "strips":
                tx = next(p for p in fig.axes if p.get_label() == f"structure-{i}")
                np.testing.assert_allclose(tx.get_position().intervalx, ax.get_position().intervalx)
                assert tx.get_position().y0 > ax.get_position().y1
    np.testing.assert_allclose(dimensions, np.tile(dimensions[0], (len(dimensions), 1)))


@pytest.mark.parametrize("mode", ["Coverage", "Sashimi", "Read structures"])
def test_trackplot_breakpoints_and_ruler_match_even_on_negative_strand(mode):
    # A terminal single-base exon after a long gap tests both endpoint conventions.
    exons = {"t": [(100, 110), (1110, 1111)]}
    tracks = {
        "lane": dict(
            coverage=[7, 0, 7],
            coverage_edges=[100, 110, 1110, 1111],
            junctions={(110, 1110): 7},
            reads=[[(80, 110), (1110, 1120)]],
        ),
        "empty": dict(coverage=[0], junctions={}, reads=[]),
    }
    fig = plot_read_evidence(
        "G",
        "chr1",
        (100, 1111),
        tracks,
        mode,
        exons=exons,
        strand=-1,
        intron_scale=0.1,
        show_junctions=mode != "Coverage",
    )
    fig.canvas.draw()
    lane, empty, ruler, models = fig.axes
    assert {ax.get_xlim() for ax in fig.axes} == {(0, 1)}
    assert len({ax.get_position().intervalx.tobytes() for ax in fig.axes}) == 1
    assert ruler.get_xticklabels()[0].get_text() == "101"
    assert ruler.get_xticklabels()[-1].get_text() == "1,111"
    assert any("− strand" in text.get_text() for text in fig.texts)
    ends = {
        t.get_text(): t.get_position()[0]
        for t in fig.texts
        if t.get_gid() in {"transcript-end--5", "transcript-end--3"}
    }
    assert ends["3′"] == pytest.approx(ruler.get_position().x0)
    assert ends["5′"] == pytest.approx(ruler.get_position().x1)
    assert any(a.get_gid() == "transcription-direction" for a in fig.artists)
    expected = [0, 10 / 111, 110 / 111, 1]
    paths = models.collections[0].get_paths()
    np.testing.assert_allclose([x for p in paths for x in p.get_extents().intervalx], expected)
    if mode == "Read structures":
        blocks = lane.collections[-1].get_segments()
        np.testing.assert_allclose(np.array(blocks)[:, :, 0].ravel(), expected)
        assert any(t.get_text() == "No aligned reads" for t in empty.texts)
    else:
        assert lane.get_ylim() == empty.get_ylim()
        depth = lane.collections[0].get_paths()[0].vertices
        np.testing.assert_allclose(np.unique(depth[depth[:, 1] == 7, 0]), expected)
        if mode == "Sashimi":
            (arc,) = lane.patches
            assert arc.get_linewidth() > 0
            np.testing.assert_allclose(arc.get_path().vertices[[0, -1], 0], expected[1:3])
            assert [t.get_text() for t in lane.texts if t.get_gid() == "junction-support"] == ["7"]
        else:
            assert not lane.patches
    buf = BytesIO()
    fig.savefig(buf, format="svg")
    assert b"<text" in buf.getvalue()


def test_depth_steps_compact_runs_and_validate_edges():
    from allos.atlas_plots import _depth_steps

    edges, values = _depth_steps({"coverage": [0, 0, 3, 3, np.nan, 7]}, (5, 11))
    np.testing.assert_array_equal(edges, [5, 7, 9, 10, 11])
    np.testing.assert_array_equal(values, [0, 3, 0, 7, 0])
    with pytest.raises(ValueError, match="Coverage edges"):
        _depth_steps({"coverage": [1, 2], "coverage_edges": [5, 9, 8]}, (5, 8))


def test_adaptive_compression_preserves_exons_and_the_requested_model_order():
    from allos.atlas_plots import _track_coordinates

    interval = (0, 100400)
    exons = {"first": [(0, 100), (100300, 100400)], "second": [(0, 100), (150, 250), (100300, 100400)]}
    knots, display = _track_coordinates(interval, exons, "auto")
    np.testing.assert_array_equal(knots, [0, 100, 150, 250, 100300, 100400])
    np.testing.assert_allclose(np.diff(display) / display[1], [1, 0.2, 1, 2, 1])
    _, linear = _track_coordinates(interval, exons, 1)
    np.testing.assert_allclose(linear, knots / interval[1])
    fig = plot_read_evidence(
        "G",
        "chr1",
        interval,
        {"track": {"coverage": [1]}},
        "Coverage",
        exons=dict(reversed(list(exons.items()))),
        intron_scale="auto",
    )
    assert [t.get_text() for t in fig.axes[-1].texts] == ["second", "first"]


def test_coverage_draws_sashimi_by_default_and_can_hide_arcs():
    tracks = {"D": dict(coverage=[10, 0, 10], coverage_edges=[10, 20, 80, 90], junctions={(20, 80): 9})}
    kwargs = dict(exons={"tx": [(10, 20), (80, 90)]})
    args = ("G", "chr1", (10, 90), tracks)
    coverage = plot_read_evidence(*args, "Coverage", **kwargs)
    alias = plot_read_evidence(*args, "Sashimi", **kwargs)
    plain = plot_read_evidence(*args, "Coverage", show_junctions=False, **kwargs)
    assert not plain.axes[0].patches
    np.testing.assert_array_equal(
        coverage.axes[0].patches[0].get_path().vertices, alias.axes[0].patches[0].get_path().vertices
    )
    np.testing.assert_array_equal(
        coverage.axes[0].collections[0].get_paths()[0].vertices,
        plain.axes[0].collections[0].get_paths()[0].vertices,
    )


def test_density_agrees_with_direct_gaussian_on_oblong_coordinates():
    from allos.atlas_plots import _DensityGrid

    rng = np.random.default_rng(42)
    # A narrow region with two dense clusters and a completely unobserved gap.
    xy = np.vstack(
        (rng.normal([0.04, 0.06], [0.02, 0.01], (100, 2)), rng.normal([0.94, 0.06], [0.02, 0.01], (100, 2)))
    )
    lo, hi = np.array([-0.04, 0]), np.array([1.01, 0.12])
    values = np.c_[xy[:, 0], xy[:, 1] + 0.1]
    use = np.arange(len(xy)) % 3 != 0
    values[~use] = 100
    grid = _DensityGrid(xy, lo, hi)
    mask = np.ones(len(xy), bool)
    actual, footprints, peak = grid.estimate(values, [mask], use, surface=False)
    weights = np.exp(-0.5 * np.sum(((xy[:, None, :] - xy[use]) / (1.05 * 4 / 256)) ** 2, axis=2))
    mass = weights.sum(axis=1)
    expected = (weights @ values[use]) / mass[:, None]
    expected[mass < 3] = np.nan
    np.testing.assert_allclose(np.column_stack(list(actual.values())), expected, atol=0.0003)
    assert not footprints[0][:, 100:150].any()
    maps, _, upper = grid.estimate(values, [mask], use, surface=True)
    assert peak == upper
    assert np.isnan(maps[0, 0][:, 100:150]).all()


@pytest.mark.parametrize("basis,reverse", [("X_umap", False), ("spatial", True)])
def test_density_surface_preserves_orientation_and_scale(tmp_path, basis, reverse):
    a, td, ids = synthetic(tmp_path, n=3)
    xy = np.repeat([[6.0, 1.0], [1.0, 6.0]], [24, 24], axis=0)
    a.obsm[basis] = xy
    a.X = sparse.csr_matrix(np.vstack((np.tile([1, 0, 1, 0], (24, 1)), np.tile([5, 0, 0, 0], (24, 1)))))
    options = dict(mode="Density", basis=basis, flip_y=reverse, layout="strips")
    points, _, _, norm_points = plot_isoform_coordinates(a, td, "G", ids[:2], **options)
    fig, _, _, norm_surface = plot_isoform_coordinates(
        a, td, "G", ids[:2], density_style="surface", **options
    )
    assert norm_surface.vmax == norm_points.vmax
    panel = next(ax for ax in fig.axes if ax.get_label() == "map-0-0")
    assert panel.yaxis_inverted() == reverse
    (image,) = panel.images
    assert image.origin == "lower"
    data = image.get_array()
    above = np.nanmean(data[data.shape[0] // 2 :])
    below = np.nanmean(data[: data.shape[0] // 2])
    np.testing.assert_allclose([above, below], [5, 1])
    assert not image.get_alpha()[:, 110:135].any()


def test_dense_expression_markers_keep_values_order_and_original_colours():
    import matplotlib as mpl
    from allos.atlas_plots import _expression_points

    fig, ax = plt.subplots()
    v = np.repeat(np.linspace(0, 1, 39), 100)
    xy = np.c_[np.arange(len(v)), v]
    cmap, norm = mpl.colormaps["viridis"], mpl.colors.Normalize(0, 1)
    _expression_points(ax, xy, v, 3.0, cmap, norm)
    assert len(ax.lines) == 39
    np.testing.assert_array_equal(np.concatenate([line.get_xydata() for line in ax.lines]), xy)
    np.testing.assert_allclose([line.get_color() for line in ax.lines], cmap(norm(v[::100])))


@pytest.mark.parametrize("strand,site", [("+", "5′"), ("-", "3′")])
def test_junction_choice_identifies_the_strand_specific_boundary(strand, site):
    tracks = {"D": dict(donor="D", cell_type="A", site_junctions={(10, 20): 12, (10, 30): 18})}
    fig = plot_junction_choice(tracks, (0, 35), "chr1", "A", strand=strand)
    labels = [t.get_text() for t in fig.axes[0].get_yticklabels()]
    assert len(labels) == 2 and all(f"({site} site)" in label for label in labels)
