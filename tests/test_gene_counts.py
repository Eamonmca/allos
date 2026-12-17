"""Gene-level AnnData and isoform usage must agree on assigned counts."""

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

import allos as al


@pytest.mark.parametrize("matrix", [np.asarray, sparse.csr_matrix, sparse.csc_matrix])
def test_sum_interleaved_transcripts_in_first_seen_order(matrix):
    var = pd.DataFrame(
        {"gene_symbol": ["Myl6", "Clta", "Myl6"], "gene_id": ["G2", "G1", "G2"]},
        index=["tx.1", "tx.2", "novel"],
    )
    raw = np.array([[250, 1, 12], [0, 0, 0], [1, 7, 0]], dtype=np.uint8)
    data = ad.AnnData(np.zeros_like(raw), var=var, layers={"umi": matrix(raw)})
    genes = al.get.gene_counts(data, layer="umi")
    assert genes.var_names.tolist() == genes.var["gene_symbol"].tolist() == ["Myl6", "Clta"]
    assert genes.var["gene_id"].tolist() == ["G2", "G1"]
    for counts in (genes.X, genes.layers["counts"]):
        assert sparse.isspmatrix_csr(counts) and counts.dtype.kind in "iu"
        # Sum without overflowing the original 8-bit storage.
        np.testing.assert_array_equal(counts.toarray(), [[262, 1], [0, 0], [1, 7]])
    genes.X.data.fill(0)
    assert genes.layers["counts"].sum() == 271
    np.testing.assert_array_equal(data.to_df(layer="umi"), raw)


def test_assigned_counts_match_usage_after_roundtrip(tmp_path):
    data = al.datasets.mouse_spatial(full_section=True)
    with pytest.warns(UserWarning, match="Matched"):
        al.pp.annotate_transcripts(data, al.datasets.mouse_gtf())
    data.obsm["X_umap"] = np.ones((data.n_obs, 2))
    data.X = np.log1p(data.X.toarray())
    before = data.copy()
    genes = al.get.gene_counts(data)
    path = tmp_path / "genes.h5ad"
    genes.write_h5ad(path)
    restored = ad.read_h5ad(path)
    assert restored.shape == (2560, 7)
    assert "allos_transcripts" not in restored.varm
    assert "gtf_sha256" not in restored.uns.get("allos", {})
    assert (restored.X != restored.layers["counts"]).nnz == 0
    # Only two of ten Myl6 transcripts have models, and only one is selected.
    totals = restored.to_df()["Myl6"]
    assert totals.sum() == 9719
    spots = al.get.isoform_usage(data, "Myl6", top_n=1)
    np.testing.assert_array_equal(
        totals, spots.set_index("obs_name").loc[totals.index, "gene_count"]
    )
    rows = al.get.isoform_usage(data, "Myl6", "array_row", top_n=1)
    expected = totals.groupby(restored.obs["array_row"]).sum()
    np.testing.assert_array_equal(rows["gene_count"], expected.loc[rows["array_row"]])

    pd.testing.assert_frame_equal(restored.obs, before.obs)
    genes.obs.iloc[0, 0] = -1
    for key in ("spatial", "X_umap"):
        np.testing.assert_array_equal(restored.obsm[key], before.obsm[key])
        genes.obsm[key][:] = 0
        np.testing.assert_array_equal(data.obsm[key], before.obsm[key])
    pd.testing.assert_frame_equal(data.obs, before.obs)
    pd.testing.assert_frame_equal(data.var, before.var)
    np.testing.assert_array_equal(data.X, before.X)
    assert (data.layers["counts"] != before.layers["counts"]).nnz == 0


def test_gene_counts_requires_named_whole_counts():
    data = al.datasets.mouse_spatial()
    with pytest.raises(ValueError, match="counts"):
        al.get.gene_counts(data, layer=None)
    data.layers["fractional"] = data.layers.pop("counts") / 2
    with pytest.raises(ValueError, match="counts"):
        al.get.gene_counts(data)
    with pytest.raises(ValueError, match="whole"):
        al.get.gene_counts(data, layer="fractional")


def test_unassigned_counts_align_by_name_after_reload(tmp_path):
    source = al.datasets.mouse_spatial(full_section=True)
    # The unassigned columns and the first-seen genes are in different orders.
    assigned = al.get.gene_counts(source)
    total = al.get.gene_counts(source, include_unassigned=True)
    assert total.var_names.equals(assigned.var_names)
    expected = source.obsm["unassigned"].loc[:, assigned.var_names].to_numpy()
    np.testing.assert_array_equal((total.X - assigned.X).toarray(), expected)
    assert assigned.X.sum() == 80679 and total.X.sum() == 195529
    assert total[:, "Myl6"].X.sum() == 11790
    assert "unassigned" not in total.obsm and "unassigned_genes" not in total.uns
    total.write_h5ad(tmp_path / "total.h5ad")
    restored = ad.read_h5ad(tmp_path / "total.h5ad")
    assert restored.uns["allos"]["include_unassigned"]
    with pytest.raises(ValueError, match="transcript counts"):
        al.get.isoform_usage(restored, "Myl6")
    with pytest.raises(ValueError, match="transcript counts"):
        al.get.gene_counts(restored)


def test_partial_gtf_and_stable_id_resolve_the_same_measured_gene():
    data = al.datasets.mouse_spatial(full_section=True)
    with pytest.warns(UserWarning, match="Matched"):
        al.pp.annotate_transcripts(data, al.datasets.mouse_gtf())
    genes = al.get.gene_counts(data)
    gene_id = genes.var.at["Myl6", "gene_id"]
    assert gene_id == "ENSMUSG00000090841"
    assert len(al.get.transcripts(data, gene=gene_id)) == 2
    table = al.get.isoform_usage(data, gene_id)
    assert table["transcript_id"].nunique() == 10
    pd.testing.assert_frame_equal(table, al.get.isoform_usage(data, "Myl6"))


def test_separate_loci_with_shared_symbol():
    var = pd.DataFrame(
        {"gene_symbol": ["Shared", "Shared", "Shared"], "gene_id": ["G2", "G1", "G2"]},
        index=["a", "b", "c"],
    )
    data = al.io.from_counts(pd.DataFrame([[2, 4, 6]], index=["x"], columns=var.index), var=var)
    genes = al.get.gene_counts(data)
    assert genes.var_names.tolist() == ["G2", "G1"]
    assert genes.var["gene_symbol"].tolist() == ["Shared", "Shared"]
    np.testing.assert_array_equal(genes.X.toarray(), [[8, 4]])
    assert al.get.isoform_usage(data, "G2")["gene_count"].tolist() == [8, 8]
    data.obsm["unassigned"] = pd.DataFrame({"Shared": [5]}, index=data.obs_names)
    with pytest.raises(ValueError, match="Multiple gene IDs"):
        al.get.gene_counts(data, include_unassigned=True)
    data.var.at["c", "gene_id"] = ""
    with pytest.raises(ValueError, match="Multiple gene IDs"):
        al.get.gene_counts(data)


def test_unassigned_only_includes_retained_genes():
    data = al.datasets.mouse_spatial(full_section=True)
    subset = data[:80, data.var["gene_symbol"].eq("Myl6")]
    with pytest.warns(UserWarning, match="outside"):
        genes = al.get.gene_counts(subset, include_unassigned=True)
    assert genes.var_names.tolist() == ["Myl6"]
    expected = subset.layers["counts"].sum() + subset.obsm["unassigned"]["Myl6"].sum()
    assert genes.X.sum() == expected


def test_unassigned_requires_labelled_whole_counts():
    data = al.datasets.mouse_spatial()
    with pytest.raises(TypeError, match="include_unassigned"):
        al.get.gene_counts(data, include_unassigned="False")
    with pytest.raises(ValueError, match="unassigned"):
        al.get.gene_counts(data, include_unassigned=True)
    data.obsm["unassigned"] = sparse.csr_matrix(np.full((len(data), 2), 0.25))
    with pytest.raises(ValueError, match="unassigned_genes"):
        al.get.gene_counts(data, include_unassigned=True)
    data.uns["unassigned_genes"] = ["Clta", "Clta"]
    with pytest.raises(ValueError, match="unique"):
        al.get.gene_counts(data, include_unassigned=True)
    data.uns["unassigned_genes"] = ["Clta", "Mbp"]
    with pytest.raises(ValueError, match="whole"):
        al.get.gene_counts(data, include_unassigned=True)
