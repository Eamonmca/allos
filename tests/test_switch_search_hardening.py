import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from allos.switch_search import (
    SwitchSearch,
    build_isoform_metrics_table,
    compute_as_similarity,
    compute_cell_level_psi,
    filter_sample_replicated_transcripts,
    get_top_n_isoforms,
)


def _switch_adata(*, sparse_matrix=False):
    # Two genuine isoforms and one low-support nuisance isoform.
    a = np.tile([10, 0, 1], (4, 1))
    b = np.tile([0, 10, 0], (4, 1))
    X = np.vstack([a, b])
    if sparse_matrix:
        X = sparse.csr_matrix(X)
    obs = pd.DataFrame(
        {"condition": ["A"] * 4 + ["B"] * 4, "sample": ["s1", "s1", "s2", "s2", "s3", "s3", "s4", "s4"]},
        index=[f"c{i}" for i in range(8)],
    )
    var = pd.DataFrame(
        {"geneId": ["g1", "g1", "g1"]},
        index=["tx1", "tx2", "tx_low"],
    )
    return ad.AnnData(X=X, obs=obs, var=var)


@pytest.mark.parametrize("sparse_matrix", [False, True])
def test_complete_switch_is_retained_and_effect_is_unsigned(sparse_matrix):
    adata = _switch_adata(sparse_matrix=sparse_matrix)
    result = SwitchSearch(adata, group_columns="condition").find_switches_chi2(
        primary_col="condition",
        method="chi2",
        min_reads=5,
        min_expected_count=None,
        fdr=1.0,
        return_all=True,
    )
    assert result.shape[0] == 1
    row = result.iloc[0]
    assert row["gene_id"] == "g1"
    assert row["n_isoforms_total"] == 3
    assert row["n_isoforms_tested"] == 2
    assert row["n_isoforms_pooled"] == 1
    assert 0 <= row["delta_pi"] <= 1
    assert row["delta_pi"] == pytest.approx(1.0)
    assert row["max_delta_transcript"] == "tx2"


@pytest.mark.parametrize(
    "bad",
    [
        np.array([[1.5, 0], [0, 2.0]]),
        np.array([[-1, 0], [0, 2]]),
        np.array([[np.nan, 0], [0, 2]]),
    ],
)
def test_invalid_count_matrices_are_rejected(bad):
    adata = ad.AnnData(
        X=bad,
        obs=pd.DataFrame({"condition": ["A", "B"]}, index=["a", "b"]),
        var=pd.DataFrame({"geneId": ["g", "g"]}, index=["t1", "t2"]),
    )
    with pytest.raises(ValueError):
        SwitchSearch(adata, group_columns="condition")


def test_count_layer_is_explicit_and_input_is_not_mutated():
    adata = _switch_adata()
    adata.layers["counts"] = adata.X.copy()
    adata.X = adata.X.astype(float) / 10
    before = adata.obs.columns.tolist()
    ss = SwitchSearch(adata, group_columns="condition", count_layer="counts")
    result = ss.find_switches_chi2(
        primary_col="condition",
        method="chi2",
        min_reads=5,
        min_expected_count=None,
        fdr=1.0,
    )
    assert not result.empty
    assert adata.obs.columns.tolist() == before
    assert "_grp" not in adata.obs


def test_cell_psi_excludes_gene_negative_cells_from_group_average():
    adata = ad.AnnData(
        X=np.array([[9, 1], [0, 0], [0, 0], [1, 9]]),
        obs=pd.DataFrame({"group": ["A", "A", "B", "B"]}, index=["a", "b", "c", "d"]),
        var=pd.DataFrame({"geneId": ["g", "g"]}, index=["t1", "t2"]),
    )
    psi = compute_cell_level_psi(adata, ["t1", "t2"])
    assert np.isnan(psi[1]).all() and np.isnan(psi[2]).all()
    metrics = build_isoform_metrics_table(adata, "group", n_jobs=1)
    t1 = metrics.loc[metrics.transcript_id == "t1"].iloc[0]
    assert t1.avg_psi_group1 == pytest.approx(0.9)
    assert t1.delta_psi == pytest.approx(0.8)


def test_cell_mode_metrics_follow_the_active_comparison_not_constructor_grouping():
    adata = _switch_adata()
    ss = SwitchSearch(adata, group_columns="sample")
    result = ss.find_switches_chi2(
        primary_col="condition",
        psi_mode="cell",
        method="chi2",
        min_reads=5,
        min_expected_count=None,
        fdr=1.0,
        return_all=True,
    )
    assert result.shape[0] == 1
    assert result.iloc[0].group_1 == "A"
    assert result.iloc[0].group_2 == "B"
    assert result.iloc[0].delta_pi == pytest.approx(1.0)


def test_similarity_top_isoforms_and_sample_filter_work_for_sparse_input():
    adata = _switch_adata(sparse_matrix=True)
    similarity = compute_as_similarity(adata, "condition", ["tx1", "tx2"])
    assert similarity.shape == (2, 2)
    assert get_top_n_isoforms(adata, "g1", top_n=1) == ["tx1"]
    filtered = filter_sample_replicated_transcripts(adata, sample_col="sample", min_samples=2, min_umi=2)
    assert set(filtered.var_names) == {"tx1", "tx2"}
