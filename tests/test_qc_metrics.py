"""Numerical checks for transcript and observation quality control."""

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

import allos as al
from allos._usage import usage


@pytest.mark.parametrize("matrix", [np.asarray, sparse.csr_matrix, sparse.csc_matrix])
def test_qc_counts_distinct_isoforms_and_preserves_input(matrix):
    # Interleaved loci share a symbol. Keep a stored zero in the empty row and column.
    raw = np.array([[250, 1, 7, 9, 0], [1, 0, 4, 0, 0], [0, 2, 2, 0, 0], [0, 0, 0, 0, 1]])
    counts = matrix(raw.copy())
    counts[3, 4] = 0
    raw[3, 4] = 0
    cells = pd.DataFrame({"total_counts": -1}, index=list("dcab"))
    features = pd.DataFrame(
        {"gene_symbol": ["Shared"] * 4 + ["Pkm"], "gene_id": ["G2", "G1", "G2", "G1", "G3"]},
        index=["t4", "t1", "t2", "t3", "empty"],
    )
    a = ad.AnnData(np.full(raw.shape, 0.25), obs=cells, var=features, layers={"umi": counts})
    before = a.copy()
    obs, var = al.pp.calculate_qc_metrics(a, layer="umi")
    assert obs.index.equals(a.obs_names) and var.index.equals(a.var_names)
    assert obs["total_counts"].tolist() == [267, 5, 4, 0]
    assert obs["n_transcripts_by_counts"].tolist() == [4, 2, 2, 0]
    assert obs["n_genes_by_counts"].tolist() == [2, 1, 2, 0]
    assert obs["n_genes_multi_isoform"].tolist() == [2, 1, 0, 0]
    assert var["total_counts"].tolist() == [251, 3, 13, 9, 0]
    assert var["n_cells_by_counts"].tolist() == [2, 2, 3, 1, 0]
    np.testing.assert_allclose(var["mean_counts"], raw.mean(axis=0))
    pd.testing.assert_frame_equal(a.obs, before.obs)
    pd.testing.assert_frame_equal(a.var, before.var)
    np.testing.assert_array_equal(a.X, before.X)
    np.testing.assert_array_equal(a.to_df(layer="umi"), raw)
    if sparse.issparse(counts):
        assert a.layers["umi"].nnz == before.layers["umi"].nnz


@pytest.mark.parametrize("dtype", [np.uint8, np.int64])
@pytest.mark.parametrize("fmt", ["csr", "csc"])
def test_qc_duplicate_coordinates_do_not_overflow_or_mutate_input(dtype, fmt):
    counts = sparse.csr_matrix(
        (np.array([250, 10, 5], dtype=dtype), [0, 0, 1], [0, 3]), shape=(1, 2)
    ).asformat(fmt)
    var = pd.DataFrame({"gene_symbol": ["Clta", "Pkm"]}, index=["tx", "other"])
    a = ad.AnnData(np.zeros(counts.shape), var=var, layers={"counts": counts})
    before = counts.copy()
    obs, var = al.pp.calculate_qc_metrics(a)
    assert obs["total_counts"].item() == 265
    assert var["total_counts"].tolist() == [260, 5]
    a.obs["group"] = "A"
    result = usage(a, "Clta", "group")
    np.testing.assert_allclose(result.cp10k(a.layers["counts"]), [10000 * 260 / 265])
    assert obs["n_transcripts_by_counts"].item() == 2
    assert var["n_cells_by_counts"].tolist() == [1, 1]
    assert obs["n_genes_multi_isoform"].item() == 0
    for key in ("data", "indices", "indptr"):
        np.testing.assert_array_equal(getattr(a.layers["counts"], key), getattr(before, key))


def test_qc_cbs1_assignment_is_per_spot_and_empty_is_undefined():
    a = al.datasets.mouse_spatial(full_section=True)
    obs, var = al.pp.calculate_qc_metrics(a)
    assigned = np.asarray(a.layers["counts"].sum(axis=1)).ravel()
    unassigned = a.obsm["unassigned"].sum(axis=1)
    assert obs["total_counts"].sum() == var["total_counts"].sum() == 80679
    np.testing.assert_array_equal(obs["unassigned_counts"], unassigned)
    np.testing.assert_allclose(obs["pct_counts_assigned"], 100 * assigned / (assigned + unassigned))
    assert obs["pct_counts_assigned"].isna().sum() == 4
    assert obs["pct_counts_assigned"].eq(0).sum() == 5


def test_qc_preserves_sparse_computation_and_requires_named_counts(monkeypatch):
    a = al.datasets.mouse_spatial()

    def reject_dense(*args, **kwargs):
        pytest.fail("QC densified a sparse matrix")

    for matrix in (sparse.csr_matrix, sparse.csc_matrix):
        monkeypatch.setattr(matrix, "toarray", reject_dense)
    al.pp.calculate_qc_metrics(a)
    a.layers["fractional"] = a.layers.pop("counts") / 2
    for layer in ("counts", None, "fractional"):
        with pytest.raises(ValueError):
            al.pp.calculate_qc_metrics(a, layer=layer)


def test_qc_inplace_persists_and_respects_existing_columns(tmp_path):
    a = al.datasets.mouse_spatial(full_section=True)
    with pytest.warns(UserWarning, match="Matched 23"):
        al.pp.annotate_transcripts(a, al.datasets.mouse_gtf())
    a.obs["total_counts"] = -1
    with pytest.raises(ValueError, match="copy"):
        al.pp.calculate_qc_metrics(a[:2], inplace=True)
    obs, var = al.pp.calculate_qc_metrics(a)
    assert al.pp.calculate_qc_metrics(a, inplace=True) is None
    a.write_h5ad(tmp_path / "qc.h5ad")
    saved = ad.read_h5ad(tmp_path / "qc.h5ad")
    assert saved.obs["total_counts"].eq(-1).all()
    for target, expected in [(saved.obs, obs), (saved.var, var)]:
        for key in expected:
            pd.testing.assert_series_equal(
                target[f"allos_{key}"],
                expected[key],
                check_names=False,
                check_categorical=False,
                check_dtype=False,
            )
    assert saved.var["allos_transcript_length"].isna().sum() == 27
    assert saved.var["allos_transcript_biotype"].eq("No model").sum() == 27
    del saved.obsm["unassigned"]
    al.pp.calculate_qc_metrics(saved, inplace=True)
    assert {"allos_unassigned_counts", "allos_pct_counts_assigned"}.isdisjoint(saved.obs)


def test_qc_blocks_agree_even_with_empty_and_oversized_rows(monkeypatch):
    from allos import _qc

    data = al.datasets.mouse_spatial()
    expected = al.pp.calculate_qc_metrics(data)
    monkeypatch.setattr(_qc, "_BLOCK_NNZ", 2)
    for result, table in zip(al.pp.calculate_qc_metrics(data), expected, strict=True):
        pd.testing.assert_frame_equal(result, table)
