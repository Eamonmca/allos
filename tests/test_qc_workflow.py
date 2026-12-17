"""Cross-check summaries, threshold decisions and plotted distributions."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

import allos as al


@pytest.fixture
def sample():
    counts = pd.DataFrame(
        [[2, 0, 2], [0, 2, 0], [1, 1, 0], [0, 0, 0]], index=list("abcd"), columns=list("xyz")
    )
    data = al.io.from_counts(counts, gene_symbols={"x": "Clta", "y": "Clta", "z": "Myl6"})
    data.obs["batch"] = pd.Categorical(["B", "B", "A", None], ["A", "B", "C"])
    data.obsm["unassigned"] = pd.DataFrame(
        {"Myl6": [0, 0, 2, 0], "Clta": [4, 0, 0, 0]}, index=counts.index
    )
    data.layers["umi"] = data.layers.pop("counts")
    data.X = np.full(data.shape, 0.125)
    return data


def test_summary_pools_before_counting_and_dividing(sample):
    frame = al.get.qc_summary(sample, "batch", groups=["B", "A"], layer="umi")
    assert frame.index.tolist() == ["B", "A"]
    assert frame["n_obs"].tolist() == [2, 1]
    assert frame["median_counts"].tolist() == [3, 2]
    assert frame["n_transcripts"].tolist() == [3, 2]
    assert frame["n_genes"].tolist() == [2, 1]
    assert frame["n_genes_multi_isoform"].tolist() == [1, 1]
    assert frame["pct_counts_assigned"].tolist() == [60, 50]
    all_counts = al.get.qc_summary(sample, layer="umi")
    assert all_counts.loc["All", "n_obs"] == 4
    assert all_counts.loc["All", "total_counts"] == 8
    assert all_counts.loc["All", "unassigned_counts"] == 6
    with pytest.raises(ValueError):
        al.get.qc_summary(sample, groups=["B"], layer="umi")


def test_gene_selection_keeps_assignment_columns_in_sync(sample):
    sample.uns["unassigned_genes"] = ["Myl6", "Clta"]
    result = al.pp.filter_genes(sample, min_isoforms=2, layer="umi")
    assert result.obsm["unassigned"].columns.tolist() == ["Clta"]
    assert result.uns["unassigned_genes"] == ["Clta"]
    assert al.get.qc_summary(result, layer="umi")["unassigned_counts"].item() == 4
    sample.obsm["unassigned"] = sparse.csr_matrix(sample.obsm["unassigned"].values)
    sample.uns["unassigned_genes"] = ["Clta", "Clta"]
    with pytest.raises(ValueError, match="unique"):
        al.pp.filter_genes(sample, min_isoforms=2, layer="umi")


def test_inferred_gene_id_survives_when_annotated_sibling_is_removed(sample):
    sample.var["gene_id"] = ["G", "", "M"]
    sample.layers["umi"] = sparse.csr_matrix([[1, 4, 1]] * 4)
    data = al.pp.filter_transcripts(sample, min_counts=8, layer="umi")
    assert data.var_names.tolist() == ["y"]
    assert al.get.isoform_usage(data, "G", layer="umi").gene_count.tolist() == [4] * 4


def test_count_rank_includes_ties_and_counts_their_support(sample):
    fig = al.pl.count_rank(sample, min_counts=2, layer="umi")
    try:
        rank, retained = fig.axes
        np.testing.assert_array_equal(rank.lines[0].get_ydata()[-4:], [4, 2, 2, 0])
        assert rank.lines[1].get_xdata()[0] == 3
        np.testing.assert_allclose(retained.lines[0].get_ydata(), [0, 50, 75, 100, 100])
    finally:
        plt.close(fig)


def test_histograms_and_violin_match_qc_columns(sample):
    hist = al.pl.qc_metrics(sample, metrics=["total_counts", "pct_counts_assigned"], layer="umi")
    violin = al.pl.qc_metrics(sample, "batch", kind="violin", metrics="total_counts", layer="umi")
    try:
        assert [sum(p.get_height() for p in ax.patches) for ax in hist.axes] == [4, 3]
        assert hist.axes[0].lines[0].get_xdata()[0] == 2
        medians = [line.get_ydata()[0] for line in violin.axes[0].lines if line.get_marker() == "o"]
        assert medians == [2, 3]
    finally:
        plt.close(hist)
        plt.close(violin)


def test_support_scatter_and_pooled_isoform_bars(sample):
    fig = al.pl.qc_scatter(sample, axis="var", layer="umi")
    bars = al.pl.isoforms_per_gene(sample, layer="umi")
    try:
        np.testing.assert_array_equal(
            fig.axes[0].collections[0].get_offsets(), [[3, 2], [3, 2], [2, 1]]
        )
        assert [p.get_height() for p in bars.axes[0].patches] == [1, 1, 0, 0]
    finally:
        plt.close(fig)
        plt.close(bars)


def test_empty_distributions_and_undefined_percentages(sample):
    sample.layers["umi"] = sparse.csr_matrix(sample.shape, dtype=int)
    for plot, kw in [
        (al.pl.qc_metrics, dict(axis="var", log=True)),
        (al.pl.qc_scatter, {}),
        (al.pl.count_rank, dict(axis="var", min_counts=2)),
        (al.pl.isoforms_per_gene, {}),
    ]:
        fig = plot(sample, layer="umi", **kw)
        try:
            fig.canvas.draw()
        finally:
            plt.close(fig)
    with pytest.raises(ValueError):
        al.pl.qc_metrics(sample, "batch", axis="var", layer="umi")


def test_density_scale_and_points_export_as_vectors(tmp_path):
    from xml.etree import ElementTree

    import matplotlib as mpl

    data = al.datasets.mouse_spatial(full_section=True)
    fig = al.pl.qc_scatter(data)
    try:
        with mpl.rc_context({"svg.fonttype": "none"}):
            fig.savefig(tmp_path / "qc.svg")
        root = ElementTree.parse(tmp_path / "qc.svg")
        assert root.findall(".//{*}text")
        assert not root.findall(".//{*}image")
    finally:
        plt.close(fig)


def test_log_support_panel_has_room_for_raw_medians():
    data = al.datasets.mouse_spatial(full_section=True)
    fig = al.pl.qc_metrics(data, axis="var", log=True)
    try:
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        for ax in fig.axes:
            left, right = [
                next(
                    t
                    for t in ax.get_children()
                    if hasattr(t, "get_text") and t.get_text() == ax.get_title(loc=loc)
                )
                for loc in ("left", "right")
            ]
            assert left.get_window_extent(renderer).x1 + 6 < right.get_window_extent(renderer).x0
    finally:
        plt.close(fig)


def test_joint_preview_is_visible_and_matches_filter_for_tied_rows(sample):
    opts = dict(min_counts=2, min_transcripts=2, layer="umi")
    preview = al.pp.filter_cells(sample, preview=True, **opts)
    fig = al.pl.qc_scatter(sample, **opts, log=True)
    try:
        fig.canvas.draw()
        ax, top, side = fig.axes
        assert preview.keep.tolist() == [True, False, True, False]
        assert "2 of 4 retained  (50.0%)" in fig.texts[0].get_text()
        assert ax.get_xlim() == top.get_xlim() and ax.get_ylim() == side.get_ylim()
        assert ax.get_xlim()[1] >= np.log1p(4) and ax.get_ylim()[1] >= np.log1p(2)
        assert [p.get_height() for p in top.patches if p.get_height()] == [1, 2, 1]
        np.testing.assert_allclose(ax.lines[0].get_xdata(), np.log1p(2))
        np.testing.assert_allclose(ax.lines[1].get_ydata(), np.log1p(2))
        assert "2" in [t.get_text() for t in ax.get_xticklabels()]
    finally:
        plt.close(fig)
    with pytest.raises(ValueError, match="default"):
        al.pl.qc_scatter(sample, **opts, axis="var")


def test_violin_preserves_raw_quartiles_on_log_axis(sample):
    sample.layers["umi"] = sparse.csr_matrix([[0, 0, 0], [8, 0, 0], [2, 0, 0], [0, 0, 0]])
    fig = al.pl.qc_metrics(
        sample, "batch", kind="violin", log=True, layer="umi", metrics="total_counts"
    )
    try:
        ax = fig.axes[0]
        np.testing.assert_allclose(ax.lines[-1].get_ydata(), np.log1p(4))
        np.testing.assert_allclose(ax.lines[-2].get_ydata(), np.log1p([2, 6]))
        assert [t.get_text() for t in ax.get_xticklabels()] == ["A\nn = 1", "B\nn = 2"]
    finally:
        plt.close(fig)
