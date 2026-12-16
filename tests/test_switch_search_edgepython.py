import numpy as np
import pandas as pd
import pytest
from anndata import AnnData
from scipy import sparse

from allos.switch_search import pseudobulk_diff_splice


def _replicated_switch(*, sparse_counts=False):
    rng = np.random.default_rng(4)
    conditions = np.repeat(["A", "B"], 3 * 12)
    replicates = np.repeat(
        [f"{condition}{rep}" for condition in ["A", "B"] for rep in range(3)],
        12,
    )
    counts = rng.poisson(4, (72, 6)).astype(np.int32)
    counts[conditions == "A", 0] += 8
    counts[conditions == "B", 1] += 8
    if sparse_counts:
        counts = sparse.csr_matrix(counts)
    adata = AnnData(
        X=counts.astype(float) / 10,
        obs=pd.DataFrame(
            {"condition": conditions, "sample": replicates},
            index=[f"cell_{i}" for i in range(72)],
        ),
        var=pd.DataFrame(
            {"geneId": np.repeat(["g_switch", "g_null"], 3)},
            index=[f"tx_{i}" for i in range(6)],
        ),
    )
    adata.layers["counts"] = counts
    return adata


@pytest.mark.parametrize("sparse_counts", [False, True])
def test_edgepython_wrapper_accepts_standardised_anndata_inputs(sparse_counts):
    result = pseudobulk_diff_splice(
        _replicated_switch(sparse_counts=sparse_counts),
        group_columns="condition",
        replicate_col="sample",
        count_layer="counts",
        min_cells=5,
        min_reads=1,
        min_isoform_fraction=0,
        return_all=True,
        n_jobs=1,
        verbose=False,
    )

    assert set(result["gene_id"]) == {"g_switch", "g_null"}
    assert set(result[["group_1", "group_2"]].itertuples(index=False, name=None)) == {("A", "B")}
    switch = result.set_index("gene_id").loc["g_switch"]
    assert switch["adj_pval"] < 0.05
    assert switch["delta_pi"] > 0
    assert switch["n_replicates_group1"] == 3
    assert switch["n_replicates_group2"] == 3


def test_edgepython_wrapper_legacy_aliases_match_canonical_inputs():
    adata = _replicated_switch()
    common = dict(
        replicate_col="sample",
        min_cells=5,
        min_reads=1,
        min_isoform_fraction=0,
        return_all=True,
        n_jobs=1,
        verbose=False,
    )
    canonical = pseudobulk_diff_splice(adata, group_columns="condition", count_layer="counts", **common)
    with pytest.warns(DeprecationWarning):
        legacy = pseudobulk_diff_splice(adata, group_col="condition", layer="counts", **common)
    cols = ["gene_id", "group_1", "group_2", "p_value", "delta_pi"]
    pd.testing.assert_frame_equal(canonical[cols], legacy[cols])


def test_edgepython_wrapper_rejects_ambiguous_or_transformed_inputs():
    adata = _replicated_switch()
    common = dict(replicate_col="sample", n_jobs=1, verbose=False)
    with pytest.raises(ValueError, match="Conflicting count layers"):
        pseudobulk_diff_splice(
            adata,
            group_columns="condition",
            count_layer="counts",
            layer="other",
            **common,
        )
    with pytest.raises(ValueError, match="non-integer"):
        pseudobulk_diff_splice(adata, group_columns="condition", count_layer=None, **common)


def test_edgepython_wrapper_validates_covariates_before_aggregation():
    adata = _replicated_switch()
    with pytest.raises(KeyError, match="missing_covariate"):
        pseudobulk_diff_splice(
            adata,
            group_columns="condition",
            replicate_col="sample",
            count_layer="counts",
            covariates="missing_covariate",
            n_jobs=1,
            verbose=False,
        )
