"""Agreement plots and tables align keys and pool raw counts before taking logs."""

import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

import allos as al


def test_comparison_aligns_genes_and_uses_named_layers(monkeypatch):
    x = sparse.csc_matrix([[250, 1, 16, 0], [1, 3, 0, 0]], dtype=np.uint8)
    y = sparse.csr_matrix([[0, 4, 25, 0]])
    var = pd.DataFrame({"gene_symbol": ["A", "B", "A", "C"]}, index=list("wxyz"))
    tx = ad.AnnData(np.zeros(x.shape), var=var, layers={"umi": x})
    genes = ad.AnnData(np.zeros(y.shape), var=pd.DataFrame(index=list("CBDA")), layers={"raw": y})
    genes.uns["allos"] = {"feature_type": "gene"}

    def reject_dense(*args, **kwargs):
        pytest.fail("The comparison expanded the count matrix")

    for matrix in (sparse.csr_matrix, sparse.csc_matrix):
        monkeypatch.setattr(matrix, "toarray", reject_dense)
    table = al.get.compare_gene_counts(tx, genes, layer="umi", other_layer="raw")
    assert table.index.tolist() == ["A", "B", "C"]
    assert table["counts_a"].tolist() == [267, 4, 0]
    assert table["counts_b"].tolist() == [0, 4, 0]
    np.testing.assert_allclose(table["log_difference"], [-np.log(268), 0, 0])
    np.testing.assert_allclose(table["log_mean"], [np.log(268) / 2, np.log(5), 0])
    pd.testing.assert_frame_equal(tx.var, var)
    assert genes.var.empty
    with pytest.raises(ValueError, match="counts"):
        al.get.compare_gene_counts(tx, genes, layer="umi")


def test_gene_comparison_bland_altman_matches_table():
    a = al.datasets.mouse_spatial(full_section=True)
    b = al.get.gene_counts(a, include_unassigned=True)
    table = al.get.compare_gene_counts(a, b)
    assert table["counts_a"].sum() == 80679
    assert table["counts_b"].sum() == 195529
    fig = al.pl.compare_gene_counts(a, b, labels=("Assigned", "Total"))
    try:
        x, y = np.log1p(table[["counts_a", "counts_b"]].to_numpy().T)
        left, right = fig.axes
        np.testing.assert_allclose(left.collections[0].get_offsets(), np.column_stack((x, y)))
        np.testing.assert_allclose(
            right.collections[0].get_offsets(), np.column_stack(((x + y) / 2, y - x))
        )
        assert "Total − Assigned" in right.get_ylabel()
        mean, margin = np.mean(y - x), 1.96 * np.std(y - x, ddof=1)
        np.testing.assert_allclose(
            [line.get_ydata()[0] for line in right.lines], [mean, mean - margin, mean + margin]
        )
    finally:
        plt.close(fig)


def test_comparison_rejects_mismatched_metadata():
    data = al.datasets.mouse_spatial()
    data.var["gene_id"] = "id-" + data.var["gene_symbol"].astype(str)
    genes = al.get.gene_counts(data)
    with pytest.raises(ValueError, match="No shared"):
        al.get.compare_gene_counts(genes[:, :1], genes[:, 1:])
    genes.var.iloc[0, genes.var.columns.get_loc("gene_id")] = "different"
    with pytest.raises(ValueError, match="Conflicting gene_id"):
        al.get.compare_gene_counts(data, genes)
    with pytest.raises(ValueError, match="labels"):
        al.pl.compare_gene_counts(data, data, labels="AB")


@pytest.mark.parametrize("count", [0, 2])
def test_constant_comparisons_have_no_correlation(count):
    data = al.datasets.mouse_spatial()
    data.layers["counts"] = sparse.csr_matrix(np.full(data.shape, count))
    single = al.get.gene_counts(data)[:, :1]
    fig = al.pl.compare_gene_counts(single, single)
    try:
        fig.canvas.draw()
        assert "Pearson r = NA" in fig.axes[0].get_title(loc="left")
        assert len(fig.axes[0].collections[0].get_offsets()) == int(count > 0)
    finally:
        plt.close(fig)


def test_comparison_bins_both_panels_on_same_detected_genes():
    n = 1200
    data = ad.AnnData(
        sparse.csr_matrix((1, n)),
        layers={
            "one": sparse.csr_matrix([np.arange(n)]),
            "two": sparse.csr_matrix([np.arange(n) % 70]),
        },
    )
    data.uns["allos"] = {"feature_type": "gene"}
    fig = al.pl.compare_gene_counts(data, data, layer="one", other_layer="two")
    try:
        fig.canvas.draw()
        left, right = (ax.collections[0] for ax in fig.axes[:2])
        assert left.get_array().sum() == right.get_array().sum() == n - 1
        assert left.get_clim() == right.get_clim()
    finally:
        plt.close(fig)
