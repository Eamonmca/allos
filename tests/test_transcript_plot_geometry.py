"""Final-size geometry and export checks. Quantification oracles live in a separate file."""

import io
import re
import warnings
import xml.etree.ElementTree as ET

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import pytest
from allos.composed_plots import (
    PublicationStyle,
    plot_isoform_heatmap_composed,
    plot_isoform_replicates_composed,
    plot_isoform_dot_composed,
    plot_isoform_stacked_bar_composed,
    plot_isoform_violin_composed,
)
from allos.transcript_plots import TranscriptPlots
from transcript_plot_gallery import synthetic, GROUPS, ABBREV, COLORS, CELL_TYPE


def test_percell_composed_selects_the_gene_and_draws_the_default_palette(tmp_path):
    from allos.composed_plots import plot_isoform_heatmap_percell_composed

    data, td, ids = synthetic(tmp_path, n=3)
    fig, selected, cells, values = plot_isoform_heatmap_percell_composed(
        transcript_data=td,
        adata=data,
        gene_id="G",
        group_col=CELL_TYPE,
        top_n=2,
    )
    fig.canvas.draw()
    counts = data[cells, ids].X.toarray()
    expected = data[cells, selected].X.toarray() / (counts.sum(axis=1, keepdims=True) + 1e-6)
    np.testing.assert_allclose(values, expected.T)


def test_transcript_junction_overlay_reads_bed_paths(tmp_path):
    from allos.transcript_plots import _tp__resolve_counts_df

    path = tmp_path / "junctions.bed"
    path.write_text("chr1\t12\t20\tJ\t8\t+\n")
    assert _tp__resolve_counts_df(str(path)).to_dict("records") == [
        {"chrom": "chr1", "start0": 12, "end0": 20, "strand": "+", "count": 8}
    ]


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def axes(fig, role):
    return next(ax for ax in fig.axes if ax.get_label() == role)


def role(artist):
    return (artist.get_gid() or "").partition("--")[0]


def plot(path, *, n=3, strand="+", groups=None, rep=False, size=(7.2, 3.6), **kwargs):
    a, td, ids = synthetic(path, n=n, strand=strand)
    options = dict(
        transcript_data=td,
        adata=a,
        gene_id="G",
        group_col=CELL_TYPE,
        transcripts=ids,
        group_labels=ABBREV,
        group_color_map=COLORS,
        publication=PublicationStyle(*size),
        visible_groups=groups or GROUPS,
    )
    options.update(kwargs)
    if rep:
        return plot_isoform_replicates_composed(**options, replicate_col="sample")
    return plot_isoform_heatmap_composed(**options)


@pytest.mark.parametrize("rep", [True, False])
@pytest.mark.parametrize("dpi", [90, 180])
def test_labels_and_missing_column(tmp_path, rep, dpi):
    groups = [GROUPS[7], "Empty", GROUPS[6]]
    fig, ids, keys, values = plot(tmp_path, groups=groups, rep=rep, add_group_color_band=True)
    fig.set_dpi(dpi)
    fig.canvas.draw()
    assert keys == groups
    labels = axes(fig, "group-labels").get_xticklabels()
    assert [t.get_text() for t in labels] == ["ImN", "Empty", "MN"]
    ruler = axes(fig, "psi-row-0" if rep else "psi-heatmap")
    strip = axes(fig, "groups-strip")
    rgba = strip.images[0].get_array()[0]
    np.testing.assert_allclose(rgba, [matplotlib.colors.to_rgba(COLORS.get(g, "#333333")) for g in groups])
    for j, t in enumerate(labels):
        x = ruler.transData.transform((j, 0))[0]
        assert abs(strip.transData.transform((j, 0))[0] - x) < 0.25
        assert abs(t.get_transform().transform(t.get_position())[0] - x) < 0.25
    if rep:
        ticks = axes(fig, "psi-row-1").get_yticklabels()
        title = next(t for t in fig.texts if t.get_text() == "PSI")
        assert title.get_window_extent().x0 - max(t.get_window_extent().x1 for t in ticks) >= 2 * dpi / 72
        assert len(values[0, 1]) == 0
        assert not any(l.get_gid() == "donors-0-1" for l in ruler.lines)
        assert any(l.get_gid() == "donors-0-2" for l in ruler.lines)
    else:
        renderer = fig.canvas.get_renderer()
        assert (
            strip.get_window_extent().y0 - max(t.get_window_extent(renderer).y1 for t in labels)
            >= 2 * dpi / 72
        )
        assert np.isnan(values[:, 1]).all()
        assert ruler.images[0].get_clim() == (0, 1)


@pytest.mark.parametrize("n,strand", [(1, "+"), (2, "-"), (3, "+"), (8, "-")])
@pytest.mark.parametrize("intron_scale", [0.08, 1.0])
def test_strands_header_exons_and_row_centres(tmp_path, n, strand, intron_scale):
    fig, ids, _, _ = plot(
        tmp_path, n=n, strand=strand, size=(8, max(3, n * 0.75 + 1)), intron_scale=intron_scale
    )
    ax = axes(fig, "transcripts")
    hm = axes(fig, "psi-heatmap")
    assert len([t for t in ax.texts if role(t) == "transcript-id"]) == n
    assert [t.get_text() for t in ax.texts if role(t) == "transcript-id"] == ["ENSMUST00000001", *ids[1:]]
    for i in range(n):
        assert abs(ax.transData.transform((0, -0.45 * i))[1] - hm.transData.transform((0, i))[1]) < 0.25
    primes = [t for t in ax.texts if role(t) == "prime"]
    assert [t.get_text() for t in primes] == (["5′", "3′"] if strand == "+" else ["3′", "5′"])
    assert [t.get_ha() for t in ax.texts if role(t) == "endpoint"] == ["left", "right"]
    glyphs = [p for p in ax.patches if role(p) == "transcript-exon"]

    def clearance():
        renderer = fig.canvas.get_renderer()
        top = max(
            p.get_window_extent(renderer).y1 + renderer.points_to_pixels(p.get_linewidth()) / 2
            for p in glyphs
        )
        return (min(t.get_window_extent(renderer).y0 for t in primes) - top) / renderer.points_to_pixels(1)

    assert clearance() >= 4
    fig.set_size_inches(8, fig.get_figheight() + 0.25)
    fig.canvas.draw()
    first = clearance()
    fig.canvas.draw()
    assert first >= 4 and abs(first - clearance()) < 1e-8
    for p in glyphs:
        p.set_visible(False)
    ax.add_patch(matplotlib.patches.Rectangle((0.5, 0.1), 0.01, 0.01))
    fig.canvas.draw()
    for p in list(ax.patches):
        p.remove()
    fig.canvas.draw()


@pytest.mark.parametrize("ext", ["png", "svg", "pdf"])
@pytest.mark.parametrize("appearance", ["classic", "fine-line"])
def test_fixed_export_keeps_text_and_dimensions(tmp_path, ext, appearance):
    fig, *_ = plot(
        tmp_path,
        add_group_color_band=True,
        add_gex_band=True,
        publication=PublicationStyle(7.2, 3.6, appearance=appearance),
    )
    dest = io.BytesIO()
    with matplotlib.rc_context({"savefig.bbox": "tight", "svg.fonttype": "path"}):
        fig.savefig(dest, format=ext, dpi=150)
        assert matplotlib.rcParams["svg.fonttype"] == "path"
    raw = dest.getvalue()
    if ext == "png":
        assert Image.open(io.BytesIO(raw)).size == (1080, 540)
    if ext == "pdf":
        box = re.search(rb"/MediaBox\s*\[\s*0\s+0\s+([\d.]+)\s+([\d.]+)", raw)
        np.testing.assert_allclose([float(x) for x in box.groups()], [518.4, 259.2])
    if ext == "svg":
        doc = ET.fromstring(raw)
        svg = "{http://www.w3.org/2000/svg}"
        assert (doc.get("width"), doc.get("height")) == ("518.4pt", "259.2pt")
        assert "ImN" in [t.text for t in doc.iter(svg + "text")]
        assert len(list(doc.iter(svg + "image"))) >= 1
        gids = [e.get("id") for e in doc.iter() if e.get("id")]
        assert len(gids) == len(set(gids))
    with pytest.raises(ValueError, match="bbox_inches"):
        fig.savefig(io.BytesIO(), format=ext, bbox_inches="tight")


@pytest.mark.parametrize(
    "gex,cat,gpos,cpos",
    [
        (False, False, "top", "bottom"),
        (True, False, "bottom", "top"),
        (False, True, "top", "top"),
        (True, True, "top", "top"),
        (True, True, "bottom", "bottom"),
        (True, True, "top", "bottom"),
    ],
)
def test_band_slots_and_scales(tmp_path, gex, cat, gpos, cpos):
    fig, *_ = plot(
        tmp_path,
        groups=[GROUPS[0]],
        add_group_color_band=cat,
        add_gex_band=gex,
        gex_band_position=gpos,
        group_band_position=cpos,
    )
    roles = {a.get_label(): a for a in fig.axes}
    assert ("GEX\nCP10k-scale" in roles) == gex
    assert ("groups-strip" in roles) == cat
    psi = roles["PSI-scale"]
    panel = roles["psi-heatmap"].get_position()
    for pos in ("top", "bottom"):
        edge = panel.y1 if pos == "top" else panel.y0
        strips = [(cat, cpos, "groups-strip"), (gex, gpos, "gex-strip")]
        if pos == "bottom":
            strips.reverse()
        for enabled, placement, name in strips:
            if enabled and placement == pos:
                strip = roles[name].get_position()
                np.testing.assert_allclose([strip.x0, strip.x1], [panel.x0, panel.x1])
                assert (strip.y0 if pos == "top" else strip.y1) == pytest.approx(edge)
                edge = strip.y1 if pos == "top" else strip.y0
    assert psi.get_ylim() == (0, 1)
    assert psi.get_position().x0 > panel.x1
    assert psi.get_position().y0 >= panel.y0 and psi.get_position().y1 <= panel.y1
    if gex:
        key = roles["GEX\nCP10k-scale"]
        assert key.get_xlabel() == "GEX\n(CP10k)"
        assert key.get_position().x0 == pytest.approx(psi.get_position().x0)
        assert (
            key.get_tightbbox(fig.canvas.get_renderer()).y0 > psi.get_tightbbox(fig.canvas.get_renderer()).y1
        )


@pytest.mark.parametrize("expression", [[1.0, 3.0], [3.0, 3.0], [np.nan, np.nan]])
def test_expression_strip_can_omit_its_scale(tmp_path, expression):
    groups = GROUPS[:2]
    kwargs = dict(groups=groups, add_gex_band=True, group_mean_cp10k=dict(zip(groups, expression)))
    scaled, *_ = plot(tmp_path, **kwargs)
    unscaled, *_ = plot(tmp_path, **kwargs, publication=PublicationStyle(7.2, 3.6, show_gex_scale=False))
    assert "GEX\nCP10k-scale" not in {ax.get_label() for ax in unscaled.axes}
    old = axes(scaled, "gex-strip").images[0]
    new = axes(unscaled, "gex-strip").images[0]
    np.testing.assert_array_equal(new.to_rgba(new.get_array()), old.to_rgba(old.get_array()))
    assert axes(unscaled, "PSI-scale").get_position().x0 > axes(unscaled, "psi-heatmap").get_position().x1
    if expression == [1.0, 3.0]:
        scale = axes(scaled, "GEX\nCP10k-scale")
        assert scale.get_ylim() == old.get_clim() == (0, 3)
        assert old.colorbar.ax is scale
        assert old.norm(1) == pytest.approx(1 / 3)
        assert [t.get_text() for t in scale.get_yticklabels()] == ["0", "1.5", "3"]


def test_fonts_resize_and_crowding(tmp_path):
    missing = "Allos missing example font"
    with pytest.warns(UserWarning, match="DejaVu Sans"):
        fig, *_ = plot(tmp_path, publication=PublicationStyle(8, 4, 8, missing))
    with pytest.warns(UserWarning, match="Increase width or height"):
        fig.set_size_inches(1.7, 1.3)
        fig.canvas.draw()
    assert tuple(fig.get_size_inches()) == (1.7, 1.3)
    with pytest.raises(ValueError, match="distinguish"):
        plot(tmp_path, group_labels={GROUPS[6]: "MN", GROUPS[7]: "MN"})


def test_replicate_jitter_single_observation_and_empty_values(tmp_path):
    a, td, ids = synthetic(tmp_path, n=2)
    a = a[:6].copy()
    a.X = a.X.tolil()
    a.X[:, :2] = 0
    a.X[1, 0] = 2
    a.X = a.X.tocsr()
    args = dict(
        transcript_data=td,
        adata=a,
        gene_id="G",
        group_col=CELL_TYPE,
        replicate_col="sample",
        transcripts=ids,
        visible_groups=[GROUPS[0]],
        publication=PublicationStyle(6, 3),
    )
    figs = [plot_isoform_replicates_composed(**args)[0] for _ in range(2)]
    lines = [axes(f, "psi-row-0").lines for f in figs]
    for row in lines:
        assert {line.get_gid() for line in row} == {"donors-0-0", "psi-midpoint-0"}
    points = [next(line for line in row if line.get_gid() == "donors-0-0") for row in lines]
    assert len(points[0].get_xdata()) == 1
    np.testing.assert_array_equal(points[0].get_xdata(), points[1].get_xdata())
    assert [patch.get_gid() for patch in axes(figs[0], "psi-row-0").patches] == ["psi-range-0"]


def test_shared_callers_and_legacy_group_slots(tmp_path):
    a, td, ids = synthetic(tmp_path, n=3)
    args = dict(transcript_data=td, adata=a, gene_id="G", group_col=CELL_TYPE, top_n=2)
    for fn in (plot_isoform_dot_composed, plot_isoform_stacked_bar_composed):
        out = fn(**args)
        expected = 3 if fn is plot_isoform_stacked_bar_composed else 2
        assert len(out) >= 3 and len(out[1]) == expected
        if expected == 3:
            assert out[1][-1] == "Other"
        out[0].canvas.draw()
    keys = [GROUPS[6], "Empty", GROUPS[7]]
    for fn, extra in [
        (plot_isoform_replicates_composed, {"replicate_col": "sample"}),
        (plot_isoform_heatmap_composed, {}),
    ]:
        fig, selected, groups, _ = fn(
            **args, visible_groups=keys, group_labels=ABBREV, transcripts=list(reversed(ids)), **extra
        )
        assert groups == keys and selected == list(reversed(ids))
        fig.canvas.draw()
        texts = [t.get_text() for t in fig.findobj(matplotlib.text.Text)]
        assert all(t in texts for t in ["MN", "Empty", "ImN"])


@pytest.mark.parametrize("sparse_input", [False, True])
def test_dot_areas_use_all_cells_full_gene_and_strict_threshold(tmp_path, sparse_input):
    import pandas as pd
    from scipy.sparse import csr_matrix

    a, td, ids = synthetic(tmp_path, n=3)
    a = a[:5].copy()
    a.obs[CELL_TYPE] = ["A", "A", "A", "B", "C"]
    counts = np.array([[1, 0, 19, 800], [1, 2, 0, 0], [0, 0, 0, 4], [2, 0, 0, 6], [0, 0, 0, 2]])
    a.layers["counts"] = csr_matrix(counts) if sparse_input else counts
    groups = ["B", "Absent", "A", "C"]
    args = dict(
        adata=a,
        transcript_data=td,
        gene_id="G",
        group_col=CELL_TYPE,
        visible_groups=groups,
        layer="counts",
        add_group_color_band=True,
    )
    fig, names, columns, psi, area = plot_isoform_dot_composed(**args, transcripts=[ids[1], ids[0]])
    assert columns == groups and names == [ids[1], ids[0]]
    np.testing.assert_allclose(psi, [[0, np.nan, 2 / 23, np.nan], [1, np.nan, 2 / 23, np.nan]])
    np.testing.assert_allclose(area, [[0, np.nan, 1 / 3, 0], [1, np.nan, 1 / 3, 0]])
    _, _, _, single_psi, single_area = plot_isoform_dot_composed(**args, transcripts=[ids[0]])
    np.testing.assert_allclose(single_psi[0], psi[1])
    np.testing.assert_allclose(single_area[0], area[1])
    panel = axes(fig, "psi-dots")
    points = panel.collections[0]
    assert points.get_clim() == (0, 1) and sum(t.get_text() == "NA" for t in panel.texts) == 4
    full_area = axes(fig, "prevalence-scale").collections[-1].get_sizes()[0]
    np.testing.assert_allclose(points.get_sizes() / full_area, [1 / 3, 1, 1 / 3])
    assert axes(fig, "PSI-scale").get_position().x0 > panel.get_position().x1
    assert all(t.get_rotation() == 30 for t in axes(fig, "group-labels").get_xticklabels())
    table = pd.DataFrame(area, index=names, columns=groups)
    _, _, _, _, indexed = plot_isoform_dot_composed(
        **args, transcripts=names, group_prevalence=table.iloc[::-1, ::-1]
    )
    np.testing.assert_allclose(indexed, area)
    with pytest.raises(ValueError, match="missing"):
        plot_isoform_dot_composed(**args, transcripts=names, group_prevalence=table.drop(columns="B"))


@pytest.mark.parametrize("sparse_input", [False, True])
def test_violin_count_distributions_and_means(tmp_path, sparse_input):
    from scipy.sparse import csr_matrix

    a, td, ids = synthetic(tmp_path, n=3)
    a = a[:6].copy()
    a.obs[CELL_TYPE] = ["A", "A", "A", "B", "B", "C"]
    counts = np.array(
        [[0, 0, 0, 100], [3, 0, 0, 200], [6, 2, 0, 0], [5, 0, 0, 0], [5, 0, 0, 0], [99, 0, 0, 0]]
    )
    a.layers["corrected"] = csr_matrix(counts) if sparse_input else counts
    args = dict(
        adata=a,
        transcript_data=td,
        gene_id="G",
        group_col=CELL_TYPE,
        visible_groups=["B", "Absent", "A", "C"],
        layer="corrected",
        min_cells_per_group=2,
    )
    fig, tids, groups = plot_isoform_violin_composed(**args, transcripts=[ids[1], ids[0]])
    assert tids == [ids[1], ids[0]] and groups == args["visible_groups"]
    for i, expected in enumerate(([0, 2 / 3], [5, 3])):
        ax = axes(fig, f"expression-row-{i}")
        means = next(c.get_segments() for c in ax.collections if c.get_gid() == "expression-means")
        np.testing.assert_allclose([seg[:, 0].mean() for seg in means], [0, 2])
        np.testing.assert_allclose([seg[0, 1] for seg in means], np.log1p(expected))
        assert [t.get_text() for t in ax.texts] == ["NA", "n=1"]
        assert ax.yaxis.get_ticks_position() == "right"
    np.testing.assert_allclose(
        axes(fig, "expression-row-0").get_ylim(), axes(fig, "expression-row-1").get_ylim()
    )
    assert all(t.get_rotation() == 30 for t in axes(fig, "group-labels").get_xticklabels())
    fig, _, _ = plot_isoform_violin_composed(**args, transcripts=[ids[0]], drop_zeros=True, log1p=False)
    seg = next(
        c.get_segments()
        for c in axes(fig, "expression-row-0").collections
        if c.get_gid() == "expression-means"
    )
    np.testing.assert_allclose([s[0, 1] for s in seg], [5, 4.5])
    with pytest.raises(ValueError, match="belong"):
        plot_isoform_violin_composed(**args, transcripts=[a.var_names[-1]])


def test_composition_preserves_counts_colour_order_and_missing_groups(tmp_path):
    a, td, ids = synthetic(tmp_path, n=3)
    a = a[:3].copy()
    a.obs[CELL_TYPE] = ["A", "B", "C"]
    a.layers["counts"] = np.array([[3, 0, 7, 100], [0, 2, 0, 4], [0, 0, 0, 12]])
    args = dict(
        adata=a,
        transcript_data=td,
        gene_id="G",
        group_col=CELL_TYPE,
        visible_groups=["B", "Absent", "A", "C"],
        layer="counts",
        add_group_color_band=True,
    )
    fig, segments, groups, v = plot_isoform_stacked_bar_composed(
        **args, transcripts=[ids[1], ids[0]], colors={ids[1]: "#c44536"}
    )
    assert segments == [ids[1], ids[0], "Other"] and groups == args["visible_groups"]
    expected = [[1, np.nan, 0, np.nan], [0, np.nan, 0.3, np.nan], [0, np.nan, 0.7, np.nan]]
    np.testing.assert_allclose(v, expected)
    fig.canvas.draw()
    panel = axes(fig, "composition")
    assert [t.get_text() for t in panel.texts] == ["NA", "NA"]
    assert [t.get_position()[0] for t in panel.texts] == [1, 3]
    key = panel.get_legend()
    assert key.texts[0].get_text().split() == ["Other", "isoforms"]
    assert key.get_window_extent().x0 > panel.bbox.x1
    assert key.get_window_extent().y1 <= panel.bbox.y1 + 0.01
    np.testing.assert_allclose(panel.collections[0].get_facecolor()[0], matplotlib.colors.to_rgba("#c44536"))
    assert all(len(c.get_paths()) == 1 for c in panel.collections)
    for collection, limits in zip(panel.collections, [(0, 1), (0, 0.3), (0.3, 1)]):
        y = collection.get_paths()[0].vertices[:, 1]
        np.testing.assert_allclose([y.min(), y.max()], limits)
    ticks = axes(fig, "group-labels").get_xticklabels()
    assert all(t.get_rotation() == 30 and t.get_fontweight() == "normal" for t in ticks)
    assert [t.get_text() for t in ticks] == groups
    for n in (1, 2, 3):
        small, ranked, _, fractions = plot_isoform_stacked_bar_composed(**args, top_n=n)
        assert ranked[:n] == [ids[1], ids[2], ids[0]][:n]
        np.testing.assert_allclose(fractions.sum(axis=0), [1, np.nan, 1, np.nan])
        assert (axes(small, "composition").get_legend() is None) == (n == 3)
    _, named, _, renormalized = plot_isoform_stacked_bar_composed(
        **args, transcripts=[ids[0]], compute_on_selection_only=True
    )
    assert named == [ids[0]]
    np.testing.assert_allclose(renormalized, [[np.nan, np.nan, 1, np.nan]])
    with pytest.raises(ValueError, match="medians"):
        plot_isoform_stacked_bar_composed(**args, estimator="cell-median")


def test_stacked_bar_legacy_layout_and_extended_default_palette(tmp_path):
    from allos.quant_plots import plot_isoform_stacked_bar

    a, td, ids = synthetic(tmp_path, n=10)
    args = dict(adata=a, transcript_data=td, gene_id="G", group_col=CELL_TYPE)
    fig, selected, groups, values = plot_isoform_stacked_bar_composed(**args, transcripts=ids)
    panel = axes(fig, "composition")
    rgba = [tuple(c.get_facecolor()[0]) for c in panel.collections]
    assert selected == ids and len(set(rgba)) == len(ids)
    diagram = axes(fig, "transcripts")
    for row, color in enumerate(rgba):
        exon = next(
            p
            for p in diagram.patches
            if role(p) == "transcript-exon" and np.isclose(p.get_y() + p.get_height() / 2, -0.45 * row)
        )
        np.testing.assert_allclose(exon.get_facecolor(), color)
    legacy, _, legacy_groups, legacy_values = plot_isoform_stacked_bar_composed(
        **args,
        transcripts=ids,
        publication=None,
        fig_width=7.2,
        show_values=True,
        add_gex_band=True,
        add_group_color_band=True,
    )
    assert "composition" not in [ax.get_label() for ax in legacy.axes]
    assert legacy_groups == groups
    np.testing.assert_allclose(legacy_values, values)
    legacy.canvas.draw()
    legacy_panel = next(ax for ax in legacy.axes if ax.get_ylabel() == "PSI")
    np.testing.assert_allclose(
        axes(legacy, "gex-strip").bbox.extents[[0, 1, 2]], legacy_panel.bbox.extents[[0, 3, 2]]
    )
    np.testing.assert_allclose(
        axes(legacy, "groups-strip").bbox.extents[[0, 3, 2]], legacy_panel.bbox.extents[[0, 1, 2]]
    )
    key = next(ax for ax in legacy.axes if "GEX" in ax.get_ylabel())
    assert legacy_panel.yaxis.get_ticks_position() == legacy_panel.yaxis.get_label_position() == "right"
    assert legacy_panel.yaxis.label.get_window_extent().x1 < key.get_tightbbox().x0
    assert key.get_tightbbox().x1 < legacy.bbox.x1
    standalone, *_ = plot_isoform_stacked_bar(a, CELL_TYPE, gene_id="G", top_n=2)
    standalone.canvas.draw()
    axis = standalone.axes[0]
    assert axis.yaxis.get_ticks_position() == axis.yaxis.get_label_position() == "right"
    assert axis.yaxis.label.get_window_extent().x1 < axis.get_legend().get_window_extent().x0


@pytest.mark.parametrize("group_count", [1, 4, 17])
def test_annotation_tiles_follow_each_bar_and_share_heatmap_scale(tmp_path, group_count):
    a, td, ids = synthetic(tmp_path, n=3)
    groups = list(dict.fromkeys(a.obs[CELL_TYPE]))[:group_count]
    groups += [f"group-{j}" for j in range(len(groups), group_count)]
    args = dict(
        adata=a,
        transcript_data=td,
        gene_id="G",
        group_col=CELL_TYPE,
        transcripts=ids[:1],
        visible_groups=groups,
        group_labels={g: str(i) for i, g in enumerate(groups)},
        add_gex_band=True,
        add_group_color_band=True,
        group_mean_cp10k=dict(zip(groups, range(group_count))),
        publication=PublicationStyle(8.7, 3.4),
    )
    bar, *_ = plot_isoform_stacked_bar_composed(**args, show_percentages=True)
    heat, *_ = plot_isoform_heatmap_composed(**args, show_percentages=True)
    panel = axes(bar, "composition")
    color_tiles = axes(bar, "groups-strip")
    gex_tiles = axes(bar, "gex-strip")
    assert color_tiles.bbox.y1 == pytest.approx(panel.bbox.y0)
    assert gex_tiles.bbox.y0 == pytest.approx(panel.bbox.y1)
    assert panel.get_legend().get_window_extent().x0 > panel.bbox.x1
    for collection in panel.collections:
        for path in collection.get_paths():
            xmin, xmax = path.vertices[:, 0].min(), path.vertices[:, 0].max()
            j = round((xmin + xmax) / 2)
            for strip in [color_tiles, gex_tiles]:
                xy = strip.collections[0].get_paths()[j].vertices
                edges = [xy[:, 0].min(), xy[:, 0].max()]
                np.testing.assert_allclose(
                    strip.transData.transform(np.column_stack((edges, [0, 0])))[:, 0],
                    panel.transData.transform([(xmin, 0), (xmax, 0)])[:, 0],
                )
    heat_key = axes(heat, "GEX\nCP10k-scale")
    bar_key = axes(bar, "GEX\nCP10k-scale")
    heat_panel = axes(heat, "psi-heatmap")
    assert axes(heat, "gex-strip").bbox.y0 == pytest.approx(heat_panel.bbox.y1)
    assert axes(heat, "groups-strip").bbox.y1 == pytest.approx(heat_panel.bbox.y0)
    np.testing.assert_allclose(heat_panel.get_xlim(), panel.get_xlim())
    np.testing.assert_allclose(heat_panel.bbox.bounds, panel.bbox.bounds)
    np.testing.assert_allclose(heat_key.get_position().bounds[1:], bar_key.get_position().bounds[1:])
    assert panel.yaxis.get_ticks_position() == panel.yaxis.get_label_position() == "right"
    assert panel.spines["right"].get_visible() and not panel.spines["left"].get_visible()
    ticks = [label.get_window_extent() for label in panel.get_yticklabels()]
    psi = panel.yaxis.label.get_window_extent()
    assert panel.bbox.x1 <= min(t.x0 for t in ticks) < max(t.x1 for t in ticks) < psi.x0
    assert psi.x1 < min(bar_key.bbox.x0, panel.get_legend().get_window_extent().x0)
    np.testing.assert_allclose(
        axes(heat, "gex-strip").images[0].get_clim(), gex_tiles.collections[0].get_clim()
    )


def test_percentage_labels_in_export_preserve_small_fractions_and_missing_values(tmp_path):
    a, td, ids = synthetic(tmp_path, n=3)
    a = a[:3].copy()
    a.obs[CELL_TYPE] = ["A", "B", "C"]
    a.X = np.array([[999, 1, 0, 0], [50, 0, 50, 0], [0, 0, 0, 1]])
    args = dict(
        adata=a,
        transcript_data=td,
        gene_id="G",
        group_col=CELL_TYPE,
        transcripts=ids[:2],
        publication=PublicationStyle(7.2, 3.6),
    )
    for plotter in [plot_isoform_heatmap_composed, plot_isoform_stacked_bar_composed]:
        for enabled in (False, True):
            fig, _, _, values = plotter(**args, show_percentages=enabled)
            svg = io.BytesIO()
            fig.savefig(svg, format="svg")
            texts = [t.text for t in ET.fromstring(svg.getvalue()).iter("{http://www.w3.org/2000/svg}text")]
            assert "NA" in texts
            assert (">99%" in texts and "50%" in texts) == enabled
            assert ("<1%" in texts) == (enabled and plotter is plot_isoform_heatmap_composed)
            assert ("0%" in texts) == (enabled and plotter is plot_isoform_heatmap_composed)
            if not enabled:
                assert not any(t and "%" in t for t in texts)
            np.testing.assert_allclose(values[:2], [[0.999, 0.5, np.nan], [0.001, 0, np.nan]], equal_nan=True)


def test_event_and_length_roles_clear_at_same_anchor(tmp_path):
    _, td, ids = synthetic(tmp_path, n=1)
    tp = TranscriptPlots(transcript_data=td)
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.set(xlim=(0, 1), ylim=(-0.5, 0.5))
    ex, st = td.get_exon_coords_and_strand(ids[0])
    mapping, _ = tp._make_global_mapping([ex])
    tp._draw_one(
        ex,
        st,
        "#0072b2",
        ids[0],
        mapping,
        y_center=0,
        cds_bounds=None,
        spliced_length=100,
        event_label="A5SS",
    )
    fig.canvas.draw()
    labels = {role(t): t.get_window_extent() for t in ax.texts}
    assert not labels["splice-event"].overlaps(labels["spliced-length"])


@pytest.mark.parametrize("strand", ["+", "-"])
def test_genomic_gaps_exon_blocks_and_arrow_direction(tmp_path, strand):
    _, td, ids = synthetic(tmp_path, n=4, strand=strand)
    tp = TranscriptPlots(transcript_data=td, intron_scale_mode="relative")
    _, exons, signs, cds, mapping, bounds, lengths, _ = tp._layout_and_mapper(
        ids, draw_cds=True, preserve_ids=True
    )
    assert [len(row) for row in exons] == [2, 2, 1, 30]
    assert bounds == (99998999, 100050120)
    assert list(lengths) == [202, 172, 50121, 210]
    assert cds[ids[0]] is not None and cds[ids[1]] is None
    for i, tid in enumerate(ids):
        fig, ax = plt.subplots()
        tp._draw_one(exons[i], signs[i], "#2874a6", tid, mapping, cds_bounds=cds[tid], y_center=0)
        genomic = sorted(tuple(sorted(pair)) for pair in exons[i])
        gaps = [line.get_xdata()[[0, -1]] for line in ax.lines]
        expected = [[mapping(a[1]), mapping(b[0])] for a, b in zip(genomic, genomic[1:])]
        np.testing.assert_allclose(gaps, expected)
        heights = [p.get_height() / tp.exon_height for p in ax.patches if role(p) == "transcript-exon"]
        assert set(np.round(heights, 2)) == ({1.0, 0.6} if cds[tid] else {1.0})
        (arrow,) = [p for p in ax.patches if isinstance(p, matplotlib.patches.FancyArrow)]
        assert np.sign(arrow._dx) == signs[i]
        plt.close(fig)
    # A retained intron belongs to the union of exons. Test intron compression
    # separately on rows containing a genuine shared gap.
    span = sorted(tuple(sorted(pair)) for pair in exons[0])
    tp.intron_scale = 0.08
    compressed, _ = tp._make_global_mapping([span])
    tp.intron_scale = 1.0
    linear, _ = tp._make_global_mapping([span])
    assert compressed(span[1][0]) - compressed(span[0][1]) < linear(span[1][0]) - linear(span[0][1])


def test_exact_versions_alias_cache_and_mixed_loci(tmp_path):
    from allos.transcript_data import TranscriptData

    a, _, ids = synthetic(tmp_path, n=3)
    path = tmp_path / "synthetic.gtf"
    text = path.read_text().replace(ids[1], "ENSMUST00000001.2")
    path.write_text(text)
    td = TranscriptData(str(path))
    a.var_names = [ids[0], "ENSMUST00000001.2", ids[2], "other"]
    del td._idx._alias_index_version
    with pytest.raises(ValueError, match="Ambiguous"):
        td.get_transcript_info("ENSMUST00000001")
    opts = dict(
        adata=a,
        transcript_data=td,
        gene_id="G",
        group_col=CELL_TYPE,
        transcripts=list(a.var_names[:2]),
        publication=PublicationStyle(8, 4),
    )
    fig, selected, _, _ = plot_isoform_heatmap_composed(**opts)
    assert selected == list(a.var_names[:2])
    assert [t.get_text() for t in axes(fig, "transcripts").texts if role(t) == "transcript-id"] == selected
    # Disagreement between the matrix and annotation must be caught before drawing.
    mixed = tmp_path / "mixed.gtf"
    mixed.write_text("\n".join("8" + s[1:] if '.2"' in s else s for s in text.splitlines()) + "\n")
    with pytest.raises(ValueError, match="chromosome"):
        plot_isoform_heatmap_composed(**dict(opts, transcript_data=TranscriptData(str(mixed))))


def test_standalone_positional_replicate_api(tmp_path):
    from allos.quant_plots import plot_isoform_replicates_from_adata

    a, _, ids = synthetic(tmp_path, n=3)
    a = a[:3].copy()
    fig, selected, groups, data = plot_isoform_replicates_from_adata(
        a, CELL_TYPE, "sample", transcripts=[ids[1], ids[2]]
    )
    assert groups == [GROUPS[0]] and selected == ids[1:]
    assert data.replicates[GROUPS[0]] == ["D1", "D2", "D3"]
    assert np.isnan(data[0, 0][0])
    assert fig.axes[0].lines[0].get_ydata().size == 2
    assert {ids[1], ids[2]}.issubset({t.get_text() for ax in fig.axes for t in ax.texts})


def test_unknown_gene_and_unannotated_transcript(tmp_path):
    a, td, ids = synthetic(tmp_path, n=2)
    args = dict(adata=a, transcript_data=td, group_col=CELL_TYPE)
    for fn, extra in [
        (plot_isoform_heatmap_composed, {}),
        (plot_isoform_replicates_composed, {"replicate_col": "sample"}),
    ]:
        _, names, groups, _ = fn(**args, gene_id="unknown", **extra)
        assert names == groups == []
        with pytest.raises(ValueError, match="No transcripts"):
            fn(**args, gene_id="unknown", publication=PublicationStyle(7, 4), **extra)
    a.var_names = [ids[0].split(".")[0] + ".8", ids[1], "other"]
    with pytest.raises(KeyError, match="exact version"):
        plot_isoform_heatmap_composed(
            **args, gene_id="G", transcripts=[a.var_names[0]], publication=PublicationStyle(7, 4)
        )


@pytest.mark.parametrize("replicate", [False, True])
def test_auto_rotation_preserves_order_and_uses_available_width(tmp_path, replicate):
    groups = ["Cortical glia", "Progenitors", "Astrocytes", "Neurons", "Microglia"]
    fig, _, returned, _ = plot(
        tmp_path, groups=groups, group_labels={}, label_rot="auto", rep=replicate, size=(7.8, 4)
    )
    labels = axes(fig, "group-labels").get_xticklabels()
    assert returned == groups == [text.get_text() for text in labels]
    assert 0 < labels[0].get_rotation() <= 90
    for first, second in zip(labels, labels[1:]):
        assert first.get_window_extent().x1 < second.get_window_extent().x0
    wide, *_ = plot(tmp_path, groups=GROUPS[:3], label_rot="auto", rep=replicate)
    assert all(t.get_rotation() == 0 for t in axes(wide, "group-labels").get_xticklabels())
    with pytest.raises(ValueError, match="PublicationStyle"):
        plot(tmp_path, label_rot="auto", publication=None, rep=replicate)


@pytest.mark.parametrize("replicate", [False, True])
@pytest.mark.parametrize("case", ["missing", "zero", "uniform"])
def test_undefined_and_constant_expression(tmp_path, replicate, case):
    a, td, ids = synthetic(tmp_path, n=2)
    a.X = np.ones(a.shape, dtype=float)
    a.X[:, :2] = 0 if case == "zero" else 1
    groups = ["absent"] if case == "missing" else GROUPS[:2]
    func = plot_isoform_replicates_composed if replicate else plot_isoform_heatmap_composed
    extras = {"replicate_col": "sample"} if replicate else {}
    fig, _, _, values = func(
        transcript_data=td,
        adata=a,
        gene_id="G",
        group_col=CELL_TYPE,
        transcripts=ids,
        visible_groups=groups,
        add_gex_band=True,
        publication=PublicationStyle(8, 4),
        **extras,
    )
    assert [t.get_text() for t in axes(fig, "GEX\nCP10k-scale").get_yticklabels()] == [
        {"missing": "NA", "zero": "0", "uniform": "6,666.7"}[case]
    ]
    strip = axes(fig, "gex-strip").images[0]
    scale = axes(fig, "GEX\nCP10k-scale")
    expected = strip.cmap.get_bad() if case == "missing" else strip.to_rgba(strip.get_array()[0, 0])
    np.testing.assert_allclose(scale.get_facecolor(), expected)
    undefined = [t for ax in fig.axes for t in ax.texts if (t.get_gid() or "").startswith("undefined-")]
    assert len(undefined) == (0 if case == "uniform" else len(ids) * len(groups))
    if replicate:
        title = next(t for t in fig.texts if t.get_text() == "PSI")
        assert title.get_window_extent().x1 < scale.get_window_extent().x0


def test_true_zero_psi_has_no_missing_marker(tmp_path):
    a, td, ids = synthetic(tmp_path, n=2)
    a.X = np.ones(a.shape, dtype=float)
    a.X[:, 0] = 0
    fig, _, _, data = plot_isoform_heatmap_composed(
        adata=a,
        transcript_data=td,
        gene_id="G",
        transcripts=ids,
        group_col=CELL_TYPE,
        visible_groups=[GROUPS[0], "absent"],
        publication=PublicationStyle(7, 3.6),
    )
    assert data[0, 0] == 0 and np.isnan(data[0, 1])
    annotations = [t.get_position() for t in axes(fig, "psi-heatmap").texts if t.get_text() == "NA"]
    assert annotations == [(1, 0), (1, 1)]


def test_heatmap_keeps_one_transcript_key_in_the_aligned_diagram(tmp_path):
    a, td, ids = synthetic(tmp_path, n=3)
    selected = [ids[2], ids[0]]
    palette = dict(zip(selected, ["#cc79a7", "#0072b2"]))
    args = dict(
        adata=a,
        transcript_data=td,
        gene_id="G",
        group_col=CELL_TYPE,
        transcripts=selected,
        colors=palette,
        visible_groups=[GROUPS[7], "Empty", GROUPS[6]],
        group_labels=ABBREV,
        add_gex_band=True,
        add_group_color_band=True,
    )
    old, *old_values = plot_isoform_heatmap_composed(**args, publication=PublicationStyle(7.2, 3.6))
    fig, rows, groups, values = plot_isoform_heatmap_composed(
        **args, publication=PublicationStyle(7.2, 3.6, appearance="fine-line")
    )
    assert [rows, groups] == old_values[:2]
    np.testing.assert_array_equal(values, old_values[2])
    np.testing.assert_array_equal(
        axes(fig, "gex-strip").images[0].get_array(), axes(old, "gex-strip").images[0].get_array()
    )
    panel = axes(fig, "psi-heatmap")
    assert panel.get_ylim() == axes(old, "psi-heatmap").get_ylim()
    assert panel.get_xlim() == axes(old, "psi-heatmap").get_xlim()
    assert panel.images[0].get_clim() == (0, 1)
    assert not panel.lines
    diagram = axes(fig, "transcripts")
    fills = {
        matplotlib.colors.to_hex(p.get_facecolor()) for p in diagram.patches if role(p) == "transcript-exon"
    }
    assert fills == set(palette.values())
    for i in range(len(rows)):
        np.testing.assert_allclose(
            diagram.transData.transform((0, -0.45 * i))[1], panel.transData.transform((0, i))[1]
        )
    np.testing.assert_array_equal(fig.canvas.buffer_rgba(), old.canvas.buffer_rgba())
    assert sum(t.get_text() == "NA" for t in panel.texts) == 2


@pytest.mark.parametrize("boxes", [False, True])
def test_fine_line_preserves_donor_points_and_box_summaries(tmp_path, boxes):
    args = dict(rep=True, box_overlay=boxes, groups=[GROUPS[7], "Empty", GROUPS[6]])
    classic, ids, groups, before = plot(
        tmp_path, **args, publication=PublicationStyle(7.2, 3.6, appearance="classic")
    )
    fine, new_ids, new_groups, after = plot(
        tmp_path, **args, publication=PublicationStyle(7.2, 3.6, appearance="fine-line")
    )
    assert (ids, groups, before.replicates) == (new_ids, new_groups, after.replicates)
    for i in range(len(ids)):
        a, b = [axes(f, f"psi-row-{i}") for f in (classic, fine)]
        assert a.spines["left"].get_visible() and not b.spines["left"].get_visible()
        assert b.spines["right"].get_bounds() == (0, 1)
        assert b.get_yticks().tolist() == [0, 0.5, 1]
        assert a.get_ylim() == b.get_ylim() and a.get_xlim() == b.get_xlim()
        for j in range(len(groups)):
            np.testing.assert_array_equal(before[i, j], after[i, j])
            by_gid = [[l for l in ax.lines if l.get_gid() == f"donors-{i}-{j}"] for ax in (a, b)]
            assert len(by_gid[0]) == len(by_gid[1])
            if by_gid[0]:
                np.testing.assert_array_equal(by_gid[0][0].get_xydata(), by_gid[1][0].get_xydata())
            medians = [
                [line for line in ax.lines if line.get_gid() == f"donor-median-{i}-{j}"] for ax in (a, b)
            ]
            vals = before[i, j]
            expected = boxes and np.isfinite(vals).sum() >= 2
            assert len(medians[0]) == len(medians[1]) == int(expected)
            if expected:
                for (median,) in medians:
                    np.testing.assert_allclose(median.get_ydata(), np.nanmedian(vals))
                assert medians[0][0].get_linewidth() == medians[1][0].get_linewidth()
                assert medians[0][0].get_color() == medians[1][0].get_color()
        assert len(a.patches) == len(b.patches)
        for pa, pb in zip(a.patches, b.patches):
            np.testing.assert_array_equal(pa.get_path().vertices, pb.get_path().vertices)
        summaries = [[l.get_xydata() for l in ax.lines if l.get_gid() is None] for ax in (a, b)]
        assert len(summaries[0]) == len(summaries[1])
        for old, new in zip(*summaries):
            np.testing.assert_array_equal(old, new)


@pytest.mark.parametrize("appearance", ["points-median", "classic", "fine-line"])
def test_publication_uses_common_type_scale_and_legend(tmp_path, appearance):
    style = PublicationStyle(7.5, 4.5, font_size=9, font_family="DejaVu Serif", appearance=appearance)
    groups = [*GROUPS[:4], "Absent", *GROUPS[4:]]
    options = dict(publication=style, groups=groups, group_labels={}, label_rot="auto")
    with matplotlib.rc_context({"font.weight": "bold", "font.style": "italic", "axes.labelweight": "bold"}):
        heat, *_ = plot(tmp_path, **options, add_group_color_band=True, show_group_legend=True)
        rep, *_ = plot(tmp_path, **options, rep=True)
    for fig, labels in [
        (heat, axes(heat, "PSI-scale").get_yticklabels()),
        (rep, axes(rep, "psi-row-0").get_yticklabels()),
    ]:
        assert [t.get_text() for t in labels] == ["0", "0.5", "1"]
        assert [t.get_color() for t in labels] == ["#40454a"] * 3
        assert [t.get_fontsize() for t in labels] == [9] * 3
        visible = [t for t in fig.findobj(matplotlib.text.Text) if t.get_visible() and t.get_text()]
        assert all(t.get_fontfamily() == ["DejaVu Serif"] for t in visible)
        assert all(t.get_fontweight() == "normal" for t in visible)
        assert all(t.get_fontstyle() == ("italic" if t.get_gid() == "gene" else "normal") for t in visible)
        (title,) = [t for t in visible if t.get_gid() == "gene"]
        assert title.get_fontsize() == pytest.approx(1.45 * 9)
        assert all(t.get_fontsize() == 9 for t in visible if t is not title)
    (legend,) = heat.legends
    assert [t.get_text() for t in legend.get_texts()] == groups
    assert not legend.get_frame_on()
    for handle, group in zip(legend.legend_handles, groups):
        expected = matplotlib.colors.to_rgba(COLORS.get(group, "#333333"))
        np.testing.assert_allclose(handle.get_facecolor(), expected)
    bounds = legend.get_window_extent()
    assert heat.bbox.contains(*bounds.min) and heat.bbox.contains(*bounds.max)
    assert bounds.y1 < min(t.get_window_extent().y0 for t in axes(heat, "group-labels").get_xticklabels())


def test_reject_unknown_publication_appearance():
    with pytest.raises(ValueError, match="appearance"):
        PublicationStyle(7, 3, appearance="other")


@pytest.mark.parametrize("rep", [True, False])
@pytest.mark.parametrize("abbreviate", [True, False])
def test_default_cell_type_labels_and_reference_style(tmp_path, rep, abbreviate):
    assert PublicationStyle(7.2, 2.8).font_family == "Arial"
    a, td, ids = synthetic(tmp_path, n=2)
    opts = dict(
        adata=a,
        transcript_data=td,
        gene_id="G",
        group_col=CELL_TYPE,
        visible_groups=GROUPS,
        group_labels=ABBREV if abbreviate else None,
    )
    if rep:
        fig, _, groups, values = plot_isoform_replicates_composed(**opts, replicate_col="sample")
    else:
        fig, _, groups, values = plot_isoform_heatmap_composed(**opts)
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="At this publication size")
        fig.savefig(io.BytesIO(), format="png", dpi=150)
    labels = axes(fig, "group-labels").get_xticklabels()
    assert [t.get_text() for t in labels] == ([ABBREV[g] for g in groups] if abbreviate else groups)
    assert all(t.get_rotation() == 30 for t in labels)
    if rep:
        for i in range(len(ids)):
            ax = axes(fig, f"psi-row-{i}")
            assert not any(ax.spines[side].get_visible() for side in ("left", "top", "bottom"))
            (background,) = ax.patches
            assert background.get_gid() == f"psi-range-{i}" and background.get_edgecolor()[-1] == 0
            np.testing.assert_allclose(
                background.get_window_extent().get_points(),
                ax.transData.transform(list(zip(ax.get_xlim(), (0, 1)))),
            )
            for j in range(len(groups)):
                points = next(l for l in ax.lines if l.get_gid() == f"donors-{i}-{j}")
                assert points.get_markersize() == 3.3
                assert background.get_zorder() < points.get_zorder()
                medians = [l for l in ax.lines if l.get_gid() == f"donor-median-{i}-{j}"]
                assert len(medians) == int(np.isfinite(values[i, j]).sum() >= 2)
                if medians:
                    np.testing.assert_allclose(medians[0].get_ydata(), np.nanmedian(values[i, j]))
        if abbreviate:
            np.testing.assert_allclose(fig.get_size_inches(), (7.2, 2.8))


def test_report_adapter_explicit_gene_denominator(tmp_path):
    a, td, ids = synthetic(tmp_path, n=3)
    options = dict(
        adata=a,
        transcript_data=td,
        gene_id="G",
        group_col=CELL_TYPE,
        replicate_col="sample",
        transcripts=ids[:1],
        psi_denominator="gene",
    )
    _, _, groups, values = plot_isoform_replicates_composed(**options)
    for j, group in enumerate(groups):
        for k, donor in enumerate(values.replicates[group]):
            rows = (a.obs[CELL_TYPE].eq(group) & a.obs["sample"].eq(donor)).to_numpy()
            counts = np.asarray(a.X[rows, :3].sum(0)).ravel()
            expected = counts[0] / counts.sum() if counts.sum() else np.nan
            np.testing.assert_allclose(values[0, j][k], expected, equal_nan=True)
    with pytest.raises(ValueError, match="psi_denominator"):
        plot_isoform_replicates_composed(**dict(options, psi_denominator="displayed"))


@pytest.mark.parametrize("rep", [False, True])
def test_deferred_publication_draw_checks_at_export(tmp_path, rep, monkeypatch):
    from allos import composed_plots

    calls = []
    check = composed_plots._check_publication_fit

    def count(*args):
        calls.append(1)
        return check(*args)

    monkeypatch.setattr(composed_plots, "_check_publication_fit", count)
    options = dict(rep=rep, label_rot="auto")
    eager, *_ = plot(tmp_path, publication=PublicationStyle(8, 4), **options)
    assert len(calls) == 1
    deferred, *_ = plot(tmp_path, publication=PublicationStyle(8, 4, defer_draw=True), **options)
    assert len(calls) == 1
    images = []
    for fig in (eager, deferred):
        output = io.BytesIO()
        fig.savefig(output, format="png", dpi=150)
        output.seek(0)
        images.append(np.asarray(Image.open(output)).copy())
    assert len(calls) == 3
    np.testing.assert_array_equal(*images)
    deferred.set_size_inches(1.7, 1.3)
    with pytest.warns(UserWarning, match="Increase width or height"):
        deferred.savefig(io.BytesIO(), format="svg")
