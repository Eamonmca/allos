"""Numerical checks on the per-cell, pseudobulk and co-detection artists."""

from io import BytesIO

import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

import allos as al


@pytest.fixture
def assay():
    counts = np.array([[8, 2, 0, 5], [1, 0, 9, 60], [0, 2, 3, 10], [0, 0, 0, 8]])
    obs = pd.DataFrame(
        {
            "type": pd.Categorical(["B", "B", "B", "A"], categories=["A", "B"]),
            "donor": ["D1", "D1", "D2", "D2"],
            "library": [100, 100, 400, 200],
        },
        index=list("abcd"),
    )
    var = pd.DataFrame({"gene_symbol": ["G", "G", "G", "H"]}, index=["t1", "t2", "t3", "h"])
    a = ad.AnnData(
        np.full(counts.shape, 0.125), obs=obs, var=var, layers={"counts": sparse.csr_matrix(counts)}
    )
    a.obsm["spatial"] = np.array([[0, 0], [1, 0], [0, 1], [1, 1]])
    return a


def test_hidden_transcripts_in_denominator_and_even_ranks(assay):
    options = dict(transcripts=["t1", "t2"], per_group=2)
    fig = al.pl.isoform_cell_heatmap(assay, "G", "type", **options)
    plt.close(fig)
    ax = fig.axes[1]
    assert [x.get_text() for x in ax.get_xticklabels()] == ["A", "B"]
    assert {t.get_text() for t in ax.texts} == {"NA", "0", "3"}
    np.testing.assert_allclose(ax.collections[0].get_array(), [[0, 0.8], [0.4, 0.2]])
    fig = al.pl.isoform_cell_heatmap(assay, "G", "type", groups=["B"], min_counts=10, **options)
    plt.close(fig)
    np.testing.assert_allclose(fig.axes[1].collections[0].get_array(), [[0.1, 0.8], [0, 0.2]])


def _heatmap_band(a, band):
    fig = al.pl.isoform_heatmap(a, "G", "type", transcripts=["t1"], add_gex_band=band)
    plt.close(fig)
    strip = next(ax for ax in fig.axes[1].child_axes if ax.collections)
    return strip.collections[0].get_array().filled(np.nan).ravel()


def test_full_library_band_matches_gene_slice_and_averages_per_cell(assay):
    assay.obs["depth"] = np.asarray(assay.layers["counts"].sum(axis=1)).ravel()
    gene = assay[:, :3].copy()
    expected = [0, 1e4 * np.mean([10 / 15, 10 / 70, 5 / 15])]
    np.testing.assert_allclose(_heatmap_band(assay, True), expected)
    np.testing.assert_allclose(_heatmap_band(gene, "depth"), expected)
    gene.obs["depth"] = pd.array([100, 100, 400, 0], dtype="Int64")
    np.testing.assert_allclose(
        _heatmap_band(gene, "depth"), [np.nan, 1e4 * np.mean([0.1, 0.1, 5 / 400])]
    )
    with pytest.raises(ValueError, match="zero library"):
        al.pl.isoform_expression(gene, "G", "type", unit="CPM", library_key="depth")
    with pytest.raises(ValueError, match="full-library"):
        _heatmap_band(gene, True)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -1, 25.5, 14])
def test_invalid_library_totals_rejected_for_both_units(assay, bad):
    assay.obs["depth"] = [bad, 100, 400, 100]
    with pytest.raises(ValueError, match="Library totals"):
        _heatmap_band(assay, "depth")
    with pytest.raises(ValueError, match="Library totals"):
        al.pl.isoform_expression(assay, "G", "type", unit="CPM", library_key="depth")


def test_gene_only_depth_cannot_be_substituted_for_full_library(assay):
    gene = assay[:, :3].copy()
    gene.obs["depth"] = [10, 10, 5, 0]
    with pytest.raises(ValueError, match="full-library"):
        _heatmap_band(gene, "depth")
    with pytest.raises(ValueError, match="full-library"):
        al.pl.isoform_expression(gene, "G", "type", unit="CPM", library_key="depth")
    with pytest.raises(ValueError, match="full-library"):
        _heatmap_band(gene, "missing")
    with pytest.raises(ValueError, match="add_gex_band"):
        _heatmap_band(gene, 1)


@pytest.mark.parametrize("unit", ["Counts", "CPM", "log2(CPM + 1)"])
@pytest.mark.parametrize("replicate", [None, "donor"])
def test_expression_pools_before_scaling_and_averaging(assay, unit, replicate):
    assay.layers["umi"] = assay.layers.pop("counts").toarray()
    fig = al.pl.isoform_expression(
        assay,
        "G",
        "type",
        groups=["B", "A"],
        transcripts=["t1"],
        replicate=replicate,
        unit=unit,
        library_key="library",
        layer="umi",
    )
    plt.close(fig)
    (row,) = [a for a in fig.axes[1].child_axes if a.axison]
    expected = 9 if unit == "Counts" else 9e6 / (200 if replicate else 600)
    if unit.startswith("log2"):
        expected = np.log2(1 + expected)
    if replicate:
        np.testing.assert_allclose(row.collections[0].get_offsets()[:, 1], [expected, 0])
        expected /= 2
    np.testing.assert_allclose([r.get_height() for r in row.patches], [expected, 0])


def test_detection_categories_and_spatial_orientation(assay):
    fig = al.pl.isoform_codetection(assay, "G", transcripts=["t1", "t2"], basis="spatial")
    plt.close(fig)
    assert fig.axes[1].yaxis_inverted()
    xy = np.vstack([c.get_offsets() for c in fig.axes[1].collections])
    np.testing.assert_array_equal(xy, assay.obsm["spatial"][[3, 1, 2, 0]])


def test_missing_sibling_is_not_a_measured_zero(assay):
    with pytest.warns(UserWarning, match="panels"):
        joined = al.concat({"partial": assay[:2, [0, 1, 3]], "full": assay[:2]}, label="batch")
    joined.obsm["X_umap"] = np.arange(8).reshape(4, 2)
    with pytest.warns(UserWarning, match="Padded zeros"):
        fig = al.pl.isoform_codetection(joined, "G", transcripts=["t3", "t1"])
        plt.close(fig)
        assert any("Incomplete panel  2" in t.get_text() for t in fig.legends[0].texts)
        fig = al.pl.isoform_cell_heatmap(joined, "G", "batch", transcripts=["t1"])
        plt.close(fig)
        assert any(t.get_text() == "NA" for t in fig.axes[1].texts)
        with pytest.raises(ValueError, match="measured"):
            al.pl.isoform_expression(joined, "G", "batch", transcripts=["t3"])


def test_invalid_options_and_library_sizes(assay):
    with pytest.raises(ValueError, match="No observations"):
        al.pl.isoform_cell_heatmap(assay, "G", "type", min_counts=100)
    with pytest.raises(ValueError, match="per_group"):
        al.pl.isoform_cell_heatmap(assay, "G", "type", per_group=True)
    with pytest.raises(ValueError, match="exactly two"):
        al.pl.isoform_codetection(assay, "G", top_n=None, basis="spatial")
    with pytest.raises(ValueError, match="full-library"):
        al.pl.isoform_expression(assay, "G", "type", unit="CPM")
    assay.obs["library"] = 60  # Passes gene counts but misses the unrelated transcript.
    with pytest.raises(ValueError, match="Library totals"):
        al.pl.isoform_expression(assay, "G", "type", unit="CPM", library_key="library")
    assay.obs.loc["a", "donor"] = None
    with pytest.raises(ValueError, match="replicate"):
        al.pl.isoform_expression(assay, "G", "type", replicate="donor")


def test_pseudobulk_keeps_replicate_means_but_cannot_show_cells(assay):
    pooled = al.get.pseudobulk(assay, "type", replicate="donor")
    fig = al.pl.isoform_expression(pooled, "G", "type", transcripts=["t1"], replicate="donor")
    plt.close(fig)
    (row,) = [a for a in fig.axes[1].child_axes if a.axison]
    np.testing.assert_allclose([r.get_height() for r in row.patches], [0, 4.5])
    with pytest.raises(ValueError, match="individual"):
        al.pl.isoform_cell_heatmap(pooled, "G", "type")
    with pytest.raises(ValueError, match="individual"):
        al.pl.isoform_codetection(pooled, "G", basis="spatial")
    with pytest.raises(ValueError, match="individual"):
        _heatmap_band(pooled, "psbulk_counts")


@pytest.mark.parametrize(
    "plot", ["isoform_cell_heatmap", "isoform_expression", "isoform_codetection"]
)
def test_annotated_full_assay_uses_native_ranking_and_tracks(plot):
    atlas = al.datasets.mouse_e18("umap", annotate=True)
    before = atlas.obs.copy()
    expected = al.get.isoform_usage(atlas, "Clta", "cell_type", top_n=2).transcript_id.unique()
    with al.pl.figure_style():
        fig = getattr(al.pl, plot)(atlas, "Clta", groupby="cell_type")
        try:
            fig.savefig(BytesIO(), format="svg", bbox_inches="tight")
            assert fig.axes[0].patches
            assert [t.get_text() for t in fig.axes[0].texts if t.get_text() in expected] == list(
                expected
            )
        finally:
            plt.close(fig)
    pd.testing.assert_frame_equal(atlas.obs, before)
