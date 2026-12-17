"""Check which cells, genes and transcripts survive and what moves with them."""

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

import allos as al


@pytest.fixture
def panel():
    # Two interleaved loci share a symbol. G2 has a silent isoform. G3 is silent.
    counts = sparse.csr_matrix(
        [
            [3, 1, 1, 0, 0, 0],
            [3, 1, 0, 0, 1, 0],
            [0, 0, 1, 0, 0, 0],
            [2, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0],
        ]
    )
    var = pd.DataFrame(
        {"gene_symbol": ["Shared"] * 5 + ["Pkm"], "gene_id": ["G2", "G1", "G2", "G2", "G1", "G3"]},
        index=["major", "alt", "minor", "silent", "rare", "absent"],
    )
    obs = pd.DataFrame({"total_counts": -1}, index=list("edcba"))
    return ad.AnnData(np.full(counts.shape, 0.25), obs=obs, var=var, layers={"umi": counts})


def test_cells_use_assigned_counts_and_inclusive_limits(panel):
    with pytest.raises(ValueError):
        al.pp.filter_cells(panel, layer="umi", min_pct_assigned=50)
    panel.obsm["unassigned"] = pd.DataFrame({"G2": [5, 7, 0, 2, 0]}, index=panel.obs_names)
    options = dict(
        layer="umi",
        min_counts=5,
        max_counts=5,
        min_genes=2,
        max_genes=2,
        min_transcripts=3,
        max_transcripts=3,
        min_pct_assigned=50,
    )
    preview = al.pp.filter_cells(panel, preview=True, **options)
    assert preview.index.equals(panel.obs_names)
    assert preview["keep"].tolist() == [True, False, False, False, False]
    assert preview["pct_counts_assigned"].isna().tolist() == [False] * 4 + [True]
    assert al.pp.filter_cells(panel, layer="umi", min_pct_assigned=0).n_obs == 4
    result = al.pp.filter_cells(panel, **options)
    assert result.obs_names.tolist() == ["e"]
    assert result.obs["total_counts"].item() == -1
    assert al.pp.filter_cells(panel, layer="umi", max_counts=2).obs_names.tolist() == list("cba")
    result.layers["umi"].data.fill(0)
    assert panel.layers["umi"].sum() == 13


def test_genes_count_distinct_cells_and_keep_every_isoform(panel, monkeypatch):
    def reject_dense(*args, **kwargs):
        pytest.fail("Filtering densified a sparse matrix")

    for matrix in (sparse.csr_matrix, sparse.csc_matrix):
        monkeypatch.setattr(matrix, "toarray", reject_dense)
    options = dict(layer="umi", min_counts=10, min_cells=4, min_isoforms=2)
    genes = al.pp.filter_genes(panel, preview=True, **options)
    assert genes.index.tolist() == ["G2", "G1", "Pkm"]
    assert genes["total_counts"].tolist() == [10, 3, 0]
    assert genes["n_cells_by_counts"].tolist() == [4, 2, 0]
    assert genes["n_isoforms_by_counts"].tolist() == [2, 2, 0]
    assert genes["keep"].tolist() == [True, False, False]
    kept = al.pp.filter_genes(panel, **options)
    assert kept.var_names.tolist() == ["major", "minor", "silent"]
    assert sparse.issparse(kept.layers["umi"])
    assert not al.pp.filter_genes(panel, layer="umi", min_isoforms=3, preview=True)["keep"].any()


def test_transcripts_use_pooled_denominators_before_any_cut(panel):
    options = dict(layer="umi", min_counts=3, min_cells=3, min_gene_counts=10, min_pct_gene=80)
    preview = al.pp.filter_transcripts(panel, preview=True, **options)
    assert preview.index.equals(panel.var_names)
    assert preview["gene_counts"].tolist() == [10, 3, 10, 10, 3, 0]
    np.testing.assert_allclose(preview["pct_gene_counts"], [80, 200 / 3, 20, 0, 100 / 3, np.nan])
    assert preview.index[preview["keep"]].tolist() == ["major"]
    assert al.pp.filter_transcripts(panel, **options).var_names.tolist() == ["major"]
    defined = al.pp.filter_transcripts(panel, layer="umi", min_pct_gene=0)
    assert defined.var_names.equals(panel.var_names[:-1])
    # Recomputing percentages after the count cut would falsely give "major" 100%.
    options["min_pct_gene"] = 81
    assert not al.pp.filter_transcripts(panel, preview=True, **options)["keep"].any()
    with pytest.raises(ValueError):
        al.pp.filter_transcripts(panel, **options)


@pytest.mark.parametrize(
    ("function", "options"),
    [
        ("filter_cells", {}),
        ("filter_cells", {"min_counts": True}),
        ("filter_cells", {"max_genes": -1}),
        ("filter_genes", {"min_cells": 1.5}),
        ("filter_transcripts", {"min_pct_gene": 101}),
        ("filter_transcripts", {"min_pct_gene": np.nan}),
    ],
)
def test_bad_filters_fail_in_preview(panel, function, options):
    with pytest.raises((TypeError, ValueError)):
        getattr(al.pp, function)(panel, layer="umi", preview=True, **options)


def test_cbs1_filter_sequence_preserves_spatial_models_and_refreshes_stored_qc(tmp_path):
    source = al.datasets.mouse_spatial(full_section=True)
    with pytest.warns(UserWarning, match="Matched 23"):
        al.pp.annotate_transcripts(source, al.datasets.mouse_gtf())
    al.pp.calculate_qc_metrics(source, inplace=True)
    spots = al.pp.filter_cells(source, min_counts=5, min_transcripts=3)
    assert spots.shape == (2406, 50)
    assert spots.var["allos_total_counts"].sum() == 80219
    result = al.pp.filter_transcripts(spots, min_counts=15, min_cells=20, min_pct_gene=1)
    result.write_h5ad(tmp_path / "filtered.h5ad")
    saved = ad.read_h5ad(tmp_path / "filtered.h5ad")
    assert saved.shape == (2406, 22)
    assert source.shape == (2560, 50) and source.obs["allos_total_counts"].sum() == 80679
    assert saved.layers["counts"].sum() == saved.obs["allos_total_counts"].sum() == 79516
    assert saved.var["allos_total_counts"].sum() == 79516
    ref = source[saved.obs_names, saved.var_names]
    np.testing.assert_array_equal(saved.obsm["spatial"], ref.obsm["spatial"])
    np.testing.assert_array_equal(saved.obsm["unassigned"], ref.obsm["unassigned"])
    assert al.get.transcripts(saved).transcript_ids.equals(al.get.transcripts(ref).transcript_ids)
