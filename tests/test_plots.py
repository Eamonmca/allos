"""Public transcript plots drawn from a standalone GTF and a reopened H5AD."""

from io import BytesIO
from xml.etree import ElementTree

import anndata as ad
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.text import Text

import allos as al


def _render(fig):
    """Read the displayed transcript IDs in top-to-bottom order and capture the canvas."""
    assert isinstance(fig, Figure)
    try:
        canvas = FigureCanvasAgg(fig)
        canvas.draw()
        labels = [
            (text.get_window_extent().y0, text.get_text())
            for text in fig.findobj(Text)
            if text.get_visible() and text.get_text().startswith("ENSMUST")
        ]
        ids = [label for _, label in sorted(labels, reverse=True)]
        return ids, np.asarray(canvas.buffer_rgba()).copy()
    finally:
        plt.close(fig)


@pytest.mark.parametrize(
    "plot",
    [
        "isoform_heatmap",
        "isoform_dotplot",
        "isoform_replicates",
        "isoform_stacked_bar",
        "isoform_violin",
    ],
)
def test_default_tracks_after_reload(plot, tmp_path):
    data = al.datasets.mouse_spatial()
    # Synthetic replicate labels exercise the renderer only.
    data.obs["sample"] = np.where(np.arange(data.n_obs) % 2, "A", "B")
    al.pp.annotate_transcripts(data, al.datasets.mouse_gtf())
    path = tmp_path / "section.h5ad"
    data.write_h5ad(path)
    restored = ad.read_h5ad(path)
    restored.X = restored.X.astype(float)
    restored.X.data.fill(0.25)
    before = restored.copy()
    options = {"replicate": "sample"} if plot == "isoform_replicates" else {}
    fig = getattr(al.pl, plot)(restored, gene="Clta", groupby="region", **options)
    ids, _ = _render(fig)
    assert ids == ["ENSMUST00000107851.9", "ENSMUST00000170241.7"]
    assert (restored.X != before.X).nnz == 0
    assert (restored.layers["counts"] != before.layers["counts"]).nnz == 0
    pd.testing.assert_frame_equal(restored.obs, before.obs)
    pd.testing.assert_frame_equal(restored.var, before.var)
    pd.testing.assert_frame_equal(
        restored.varm["allos_transcripts"], before.varm["allos_transcripts"]
    )


@pytest.mark.parametrize(
    "plot", ["isoform_replicates", "isoform_violin", "isoform_heatmap", "isoform_dotplot"]
)
def test_transcript_midlines_align_with_plot_rows(plot):
    data = al.datasets.mouse_spatial()
    data.obs["sample"] = np.arange(data.n_obs) % 2
    al.pp.annotate_transcripts(data, al.datasets.mouse_gtf())
    options = {"replicate": "sample"} if plot == "isoform_replicates" else {}
    fig = getattr(al.pl, plot)(data, "Clta", "region", top_n=3, figsize=(11, 5), **options)
    ids, _ = _render(fig)
    tracks, panel = fig.axes
    # Compare display coordinates after layout. The first line is the genomic ruler.
    midlines = [line.get_window_extent().intervaly.mean() for line in tracks.lines[1:]]
    if plot in {"isoform_replicates", "isoform_violin"}:
        rows = [row.bbox.intervaly.mean() for row in panel.child_axes if row.axison]
    else:
        rows = [panel.transData.transform((0, i))[1] for i in range(len(ids))]
    assert len(rows) == len(ids) == 3
    np.testing.assert_allclose(midlines, rows)


def test_explicit_tracks_standalone_reference_and_editable_svg():
    data = al.datasets.mouse_spatial()
    ids = ["ENSMUST00000107847.9", "ENSMUST00000107849.9"]
    options = dict(gene="Clta", groupby="region", transcripts=ids.copy())
    td = al.io.read_gtf(al.datasets.mouse_gtf())
    labels, standalone = _render(al.pl.isoform_heatmap(data, transcript_data=td, **options))
    assert labels == ids
    assert "allos_transcripts" not in data.varm
    labels, no_models = _render(al.pl.isoform_heatmap(data, **options))
    assert labels == ids
    assert not np.array_equal(no_models, standalone)

    al.pp.annotate_transcripts(data, td)
    fig = al.pl.isoform_heatmap(data, **options)
    _, attached = _render(fig)
    np.testing.assert_array_equal(attached, standalone)
    svg = BytesIO()
    with mpl.rc_context({"svg.fonttype": "none"}):
        fig.savefig(svg, format="svg")
    text = ElementTree.fromstring(svg.getvalue()).findall(".//{http://www.w3.org/2000/svg}text")
    assert set(ids).issubset({"".join(node.itertext()) for node in text})


def test_plots_never_fall_back_to_x():
    data = al.datasets.mouse_spatial()
    del data.layers["counts"]
    with pytest.raises((KeyError, ValueError), match="counts"):
        al.pl.isoform_heatmap(data, gene="Clta", groupby="region")


def test_partial_models_keep_unmatched_counts_and_full_colour(tmp_path):
    td = al.io.read_gtf(al.datasets.mouse_gtf())
    tid = "ENSMUST00000107851.9"
    counts = pd.DataFrame([[2, 6, 2], [0, 0, 0]], index=["a", "b"], columns=[tid, "novel", "x"])
    data = al.io.from_counts(counts, gene_symbols={tid: "Clta", "novel": "Clta", "x": "Pkm"})
    data.obs["group"] = ["A", "B"]
    with pytest.warns(UserWarning, match="Matched 1"):
        al.pp.annotate_transcripts(data, td)
    path = tmp_path / "partial.h5ad"
    data.write_h5ad(path)
    restored = ad.read_h5ad(path)
    fig = al.pl.isoform_heatmap(restored, "Clta", "group", add_gex_band=True)
    labels = [text.get_text() for text in fig.findobj(Text)]
    assert {"novel", "No GTF match", "25%", "75%", "GEX\n(CP10k)"} <= set(labels)
    assert labels.count("NA") == 2
    exons = fig.axes[0].patches
    assert len(exons) > 1 and len({p.get_facecolor() for p in exons}) == 1
    assert len({p.get_height() for p in exons}) == 2
    _render(fig)


def test_reference_mismatch_checked_even_for_hidden_isoform():
    td = al.io.read_gtf(al.datasets.mouse_gtf())
    data = al.datasets.mouse_spatial()
    data.var["gene_symbol"] = data.var["gene_symbol"].astype(object)
    data.var.loc["ENSMUST00000107851.9", "gene_symbol"] = "Snap25"
    with pytest.raises(ValueError, match="Conflicting gene_symbol"):
        al.pl.isoform_heatmap(
            data,
            "Snap25",
            "region",
            transcript_data=td,
            transcripts=td.get_transcripts_by_gene_name("Snap25")[:1],
        )


def test_group_colours_and_reordering():
    data = al.datasets.mouse_spatial()
    data.obs["group"] = pd.Categorical(np.arange(data.n_obs) % 3)
    data.uns["group_colors"] = ["red", "green", "blue"]
    fig = al.pl.isoform_dotplot(data, "Clta", "group", groups=[2, 0])
    strip = fig.axes[1].child_axes[0]
    assert [bar.get_facecolor() for bar in strip.patches] == [
        mpl.colors.to_rgba("blue"),
        mpl.colors.to_rgba("red"),
    ]
    _render(fig)
