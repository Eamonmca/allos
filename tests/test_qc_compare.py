"""Cross-dataset comparisons use independent observations and explicit gene overlap."""

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

import allos as al
from allos.get import compare_gene_counts, compare_qc


def _library(raw, symbols):
    counts = sparse.csr_matrix(raw)
    var = pd.DataFrame({"gene_symbol": list(symbols)}, index=[f"t{i}" for i in range(len(symbols))])
    return ad.AnnData(np.full(counts.shape, 0.125), var=var, layers={"umi": counts})


def test_compare_qc_uses_each_panel_and_the_combined_filter(monkeypatch):
    x = _library([[1, 2, 1], [0, 0, 4], [1, 0, 1], [0, 0, 0]], "AAB")
    y = _library([[2, 2], [4, 4]], "CC")
    y.obsm["unassigned"] = pd.DataFrame({"C": [4, 0]}, index=y.obs_names)

    def reject_dense(*args, **kwargs):
        pytest.fail("The comparison expanded the count matrix")

    monkeypatch.setattr(sparse.csr_matrix, "toarray", reject_dense)
    with pytest.warns(UserWarning, match="medians and thresholds"):
        frame = compare_qc({"X": x, "B": y}, layer="umi", min_counts=4, min_transcripts=2)
    assert frame.index.name == "dataset" and frame.index.tolist() == ["X", "B"]
    assert frame.n_obs.tolist() == [4, 2]
    assert frame.n_vars.tolist() == [3, 2]
    assert frame.total_counts.tolist() == [10, 12]
    assert frame.median_counts.tolist() == [3, 6]
    assert frame.median_transcripts.tolist() == [1.5, 2]
    assert frame.median_genes.tolist() == [1.5, 1]
    assert frame.median_multi_isoform_genes.tolist() == [0, 1]
    assert frame.pct_empty.tolist() == [25, 0]
    assert np.isnan(frame.loc["X", "pct_counts_assigned"])
    assert frame.loc["B", "pct_counts_assigned"] == 75
    assert frame.n_obs_kept.tolist() == [1, 2]
    assert frame.pct_obs_kept.tolist() == [25, 100]
    assert frame.pct_counts_kept.tolist() == [40, 100]
    assert x.obs.empty and y.obs.empty


@pytest.mark.filterwarnings("error")
def test_compare_qc_warns_on_different_panels_but_not_feature_order():
    x = _library([[1, 0]], "AB")
    unlabelled = x.copy()
    x.var["gene_id"] = ["G1", "G2"]
    y = x[:, ::-1].copy()
    compare_qc({"x": x, "y": y}, layer="umi")
    for column in ("gene_symbol", "gene_id", "transcript"):
        z = y.copy()
        if column == "transcript":
            z.var_names = ["new", "t0"]
        else:
            z.var.loc["t1", column] = "new"
        with pytest.warns(UserWarning, match="gene assignments"):
            compare_qc({"reference": unlabelled, "x": x, "y": z}, layer="umi")


def test_compare_qc_zeros_and_no_filter():
    x = _library([[0, 0], [1, 0]], "AB")
    panels = {"all": x, "empty": x[:1]}
    frame = compare_qc(panels, layer="umi")
    assert "n_obs_kept" not in frame and "pct_counts_assigned" not in frame
    assert frame.pct_empty.tolist() == [50, 100]
    frame = compare_qc(panels, layer="umi", min_counts=0)
    assert frame.pct_obs_kept.tolist() == [100, 100]
    assert np.isnan(frame.loc["empty", "pct_counts_kept"])
    frame = compare_qc(panels, layer="umi", min_transcripts=2)
    assert frame.n_obs_kept.tolist() == [0, 0]
    assert frame.loc["all", "pct_counts_kept"] == 0


def test_compare_qc_input_validation():
    x = _library([[1]], "A")
    panels = {"a": x, "b": x}
    for bad in ([x, x], {"a": x}, {"a": x, " ": x}, {"a": x, " a": x}, {"a": x, "b": x[:0]}):
        with pytest.raises(ValueError):
            compare_qc(bad, layer="umi")
    with pytest.raises(TypeError, match="AnnData"):
        compare_qc({"a": x, "b": None}, layer="umi")
    with pytest.raises(ValueError, match="Missing counts"):
        compare_qc(panels)
    with pytest.raises(TypeError, match="min_counts"):
        compare_qc(panels, layer="umi", min_counts=True)


def test_cpm_uses_only_shared_genes_and_preserves_raw_counts():
    x = _library([[1, 1, 2, 100, 0]], "AABXC")
    y = _library([[0, 6, 1000, 2]], "CBYA")
    genes = al.get.gene_counts(y, layer="umi")
    frame = compare_gene_counts(x, genes, layer="umi", scale="cpm")
    assert frame.index.tolist() == ["A", "B", "C"]
    assert frame.counts_a.tolist() == [2, 2, 0]
    assert frame.counts_b.tolist() == [2, 6, 0]
    assert frame.cpm_a.tolist() == [500000, 500000, 0]
    assert frame.cpm_b.tolist() == [250000, 750000, 0]
    u, v = np.log1p(frame.cpm_a), np.log1p(frame.cpm_b)
    np.testing.assert_allclose(frame.log_mean, (u + v) / 2)
    np.testing.assert_allclose(frame.log_difference, v - u)
    raw = compare_gene_counts(x, genes, layer="umi")
    assert list(raw) == ["counts_a", "counts_b", "log_mean", "log_difference"]


def test_cpm_is_invariant_to_library_scaling_and_requires_depth():
    x = _library([[1, 2, 100]], "ABX")
    y = _library([[20, 10], [4, 2]], "BA")
    opts = dict(layer="umi", other_layer="umi", scale="cpm")
    frame = compare_gene_counts(x, y, **opts)
    np.testing.assert_array_equal(frame.log_difference, [0, 0])
    with pytest.raises(ValueError, match="positive counts"):
        compare_gene_counts(x, _library([[0, 1]], "AY"), **opts)
    with pytest.raises(ValueError, match="scale"):
        compare_gene_counts(x, y, scale="log")


def test_comparison_plots_report_raw_decisions_and_scaled_values():
    import matplotlib.pyplot as plt

    x = _library([[1, 0], [1, 1], [0, 0]], "AB")
    y = _library([[4, 2]], "AB")
    fig = al.pl.compare_qc({"first": x, "second": y}, layer="umi", min_transcripts=2)
    try:
        fig.canvas.draw()
        labels = [t.get_text() for t in fig.axes[0].texts]
        assert "33.3%" in labels and "66.7%" in labels and labels.count("100.0%") == 2
    finally:
        plt.close(fig)
    fig = al.pl.compare_gene_counts(x, y, layer="umi", other_layer="umi", scale="cpm")
    try:
        fig.canvas.draw()
        left, right = fig.axes
        np.testing.assert_allclose(left.get_xlim(), left.get_ylim())
        assert left.bbox.width == pytest.approx(left.bbox.height)
        np.testing.assert_allclose(right.collections[0].get_offsets()[:, 1], 0)
        np.testing.assert_allclose(
            left.collections[0].get_offsets()[:, 0], np.log1p(np.array([2, 1]) * 1e6 / 3)
        )
        assert "CPM" in left.get_ylabel()
    finally:
        plt.close(fig)
