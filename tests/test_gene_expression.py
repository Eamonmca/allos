"""Group expression shares the PSI denominator and the heatmap normalisation."""

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

import allos as al


@pytest.fixture
def cells():
    labels = pd.Categorical(["A", "B", "A", None, "A", "C"], categories=list("BCAD"), ordered=True)
    data = ad.AnnData(
        obs=pd.DataFrame({"type": labels}, index=list("abcdef")),
        var=pd.DataFrame({"gene_symbol": ["Clta", "Clta", "Myl6"]}, index=["tx1", "tx2", "tx3"]),
        layers={
            "counts": sparse.csr_matrix(
                [[2, 1, 7], [0, 0, 5], [0, 1, 1], [6, 8, 1], [0, 0, 0], [0, 0, 0]]
            )
        },
    )
    return data


def test_expression_follows_usage(cells):
    result = al.get.gene_expression(cells, "Clta", "type")
    assert result.index.tolist() == ["B", "C", "A"]
    assert result.index.dtype == cells.obs["type"].dtype
    assert result["count"].tolist() == [0, 0, 4]
    np.testing.assert_allclose(result["mean"], [0, 0, 4 / 3])
    np.testing.assert_allclose(result["detected"], [0, 0, 2 / 3])
    assert result.cells.tolist() == [1, 1, 3]
    usage = al.get.isoform_usage(cells, "Clta", "type", transcripts=["tx1"])
    np.testing.assert_array_equal(result["count"], usage.gene_count)


def test_expression_numeric_groups_and_alternate_layer(cells):
    cells.obs["batch"] = pd.Series([7, 42, 7, None, 7, 13], dtype="Int32", index=cells.obs_names)
    cells.layers["raw"] = cells.layers.pop("counts").toarray()
    result = al.get.gene_expression(cells, "Clta", "batch", groups=[42, 7], layer="raw")
    assert result.index.tolist() == [42, 7]
    assert result.index.dtype == cells.obs.batch.dtype
    assert result["count"].tolist() == [0, 4]
    assert result.cells.tolist() == [1, 3]


def test_cp10k_only_changes_mean(cells):
    result = al.get.gene_expression(cells, "Clta", "type", unit="CP10k")
    np.testing.assert_allclose(result["mean"], [0, np.nan, 4000])
    np.testing.assert_allclose(result["detected"], [0, 0, 2 / 3])
    assert result["count"].tolist() == [0, 0, 4]
    assert result.cells.tolist() == [1, 1, 3]
    cells.obs["depth"] = cells.layers["counts"].sum(axis=1).A1
    subset = cells[:, :2].copy()
    result.index = result.index.remove_unused_categories()
    pd.testing.assert_frame_equal(
        result, al.get.gene_expression(subset, "Clta", "type", unit="cp10k", library_key="depth")
    )
    with pytest.raises(ValueError, match="full-library"):
        al.get.gene_expression(subset, "Clta", "type", unit="cp10k")
    with pytest.raises(ValueError, match="library_key"):
        al.get.gene_expression(subset, "Clta", "type", library_key="depth")
    with pytest.raises(ValueError, match="unit"):
        al.get.gene_expression(subset, "Clta", "type", unit="relative")
    with pytest.raises(ValueError, match="groupby"):
        al.get.gene_expression(subset, "Clta", None)
