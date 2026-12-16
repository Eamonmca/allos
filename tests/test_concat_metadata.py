"""Lossless Allos annotations on combined transcript axes."""

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

import allos as al
from allos._concat_metadata import attach_metadata
from allos.transcript_data import MODELS

A, B = "ENSMUST00000164181.1", "ENSMUST00000218127.1"


def _sample(ids, symbols, gene_ids=None):
    var = pd.DataFrame({"gene_symbol": symbols}, index=ids)
    if gene_ids is not None:
        var["gene_id"] = gene_ids
    return al.io.from_counts(
        pd.DataFrame([np.arange(1, len(ids) + 1)], index=["cell"], columns=ids), var=var
    )


def _join(*data, join="outer"):
    matrices = [ad.AnnData(X=d.layers["counts"], obs=d.obs, var=d.var) for d in data]
    result = ad.concat(matrices, join=join, index_unique="-")
    result.layers["counts"] = result.X.copy()
    result.uns["allos"] = {"other": 1}
    attach_metadata(result, dict(enumerate(data)))
    assert result.uns["allos"]["other"] == 1
    return result


def test_partial_gtf_union_and_unmatched_ids_survive_h5ad(tmp_path):
    a = _sample([A, "novel"], ["Myl6"] * 2)
    b = _sample([B, A], ["Myl6"] * 2)
    c = _sample(["Clta.1", A], ["Clta", "Myl6"])
    with pytest.warns(UserWarning, match="Matched 1"):
        al.pp.annotate_transcripts(a, al.datasets.mouse_gtf())
    al.pp.annotate_transcripts(b, al.datasets.mouse_gtf())
    combined = _join(c, b, a)
    combined.write_h5ad(tmp_path / "joined.h5ad")
    reloaded = ad.read_h5ad(tmp_path / "joined.h5ad")
    assert reloaded.uns["allos"]["gtf_sha256"] == a.uns["allos"]["gtf_sha256"]
    td = al.get.transcripts(reloaded[:, [B, "novel", A]])
    assert td.transcript_ids.tolist() == [B, A]
    assert td.get_transcript_length(A) == 665
    assert reloaded.varm[MODELS].loc["novel", "reference_id"] == ""
    assert reloaded.varm[MODELS].loc["Clta.1", "reference_id"] == ""
    assert MODELS not in c.varm and "gene_id" not in a.var
    inner = _join(a, c, join="inner")
    assert inner.var_names.tolist() == [A]
    assert al.get.transcripts(inner).transcript_ids.tolist() == [A]


def test_conflicting_models_and_references_are_rejected():
    a = _sample([A], ["Myl6"])
    al.pp.annotate_transcripts(a, al.datasets.mouse_gtf())
    b = a.copy()
    b.varm[MODELS].loc[A, "intervals"] = "{}"
    with pytest.raises(ValueError, match="intervals"):
        _join(a, b)
    b.uns["allos"]["gtf_sha256"] = "elsewhere"
    with pytest.raises(ValueError, match="GTF"):
        _join(a, b)


@pytest.mark.parametrize("column", ["gene_symbol", "gene_id"])
def test_conflicts_detected_before_inner_subset(column):
    a = _sample(["n", "x"], ["Myl6", "Clta"], ["g1", "g2"])
    b = a.copy()
    b.var.loc["x", column] = "different"
    with pytest.raises(ValueError, match=column):
        _join(a, b, a[:, ["n"]], join="inner")


def test_unassigned_sparse_alignment_and_excluded_siblings(monkeypatch):
    x = _sample(["a", "b", "c", "d"], ["A", "B", "A", "D"], ["", "gB", "gA", "gD"])
    y = _sample(["b", "a"], ["B", "A"])
    x.obsm["unassigned"] = pd.DataFrame(
        {"gB": [3], "A": [250], "D": [100]}, index=x.obs_names, dtype="uint8"
    )
    y.obsm["unassigned"] = sparse.csr_matrix([[9, 4]])
    # Only x has stable IDs. Exact transcript matches provide the link to y.
    y.uns["unassigned_genes"] = ["gA", "B"]

    def reject_dense(*args, **kwargs):
        pytest.fail("A sparse matrix was expanded")

    monkeypatch.setattr(sparse.csr_matrix, "toarray", reject_dense)
    joined = _join(x, y, join="inner")
    assert joined.var.loc["a", "gene_id"] == "gA"
    assert sparse.isspmatrix_csr(joined.obsm["unassigned"])
    assert joined.uns["unassigned_genes"] == ["A", "B"]
    assert (joined.obsm["unassigned"] != sparse.csr_matrix([[250, 3], [9, 4]])).nnz == 0
    assert al.get.gene_counts(joined, include_unassigned=True).X.sum() == 272


def test_shared_symbol_uses_local_locus_and_rejects_mixed_coverage():
    x, y = (_sample([k], ["Shared"], [k]) for k in ("g1", "g2"))
    x.obsm["unassigned"] = pd.DataFrame({"Shared": [9]}, index=x.obs_names)
    with pytest.raises(ValueError, match="unassigned"):
        _join(x, y)
    y.obsm["unassigned"] = pd.DataFrame({"Shared": [5]}, index=y.obs_names)
    joined = _join(x, y)
    assert joined.uns["unassigned_genes"] == ["g1", "g2"]
    np.testing.assert_array_equal(joined.obsm["unassigned"].toarray(), [[9, 0], [0, 5]])
    z = _sample(["g1", "g2"], ["Shared", "Shared"])
    z.obsm["unassigned"] = pd.DataFrame({"Shared": [1]}, index=z.obs_names)
    with pytest.raises(ValueError, match="split unassigned"):
        _join(z, x, y)
