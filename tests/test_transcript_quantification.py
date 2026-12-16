"""Count-based oracles independent of the plotting layer."""

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse
from allos.composed_plots import _compute_gex_vals
from allos.quant_plots import _composed_psi, _gene_cp10k


def counts(matrix_type=np.asarray):
    # The third transcript is deliberately hidden; B belongs to a different gene.
    x = [[2, 3, 5, 90], [4, 1, 5, 990], [0, 0, 0, 77], [1, 0, 0, 0]]
    obs = pd.DataFrame({"ct": ["G", "G", "G", "H"], "donor": ["D1", "D1", "D2", "D1"]}, index=list("abcd"))
    var = pd.DataFrame({"geneId": ["A", "A", "A", "B"]}, index=["t1", "t2", "t3", "other"])
    return ad.AnnData(matrix_type(x), obs=obs, var=var)


@pytest.mark.parametrize("kind", [np.asarray, sparse.csr_matrix, sparse.csc_matrix])
@pytest.mark.parametrize("view", [False, True])
def test_saved_four_cell_fixture(kind, view):
    a = counts(kind)
    if view:
        a = a[:, :]
    old = a.to_df().copy()
    ids, groups, p = _composed_psi(
        a, "A", "ct", transcripts=["t2", "t1"], replicate_col="donor", visible_groups=["H", "unused", "G"]
    )
    assert ids == ["t2", "t1"] and groups == ["H", "unused", "G"]
    assert p.replicates == {"H": ["D1"], "unused": [], "G": ["D1", "D2"]}
    np.testing.assert_allclose(p[0, 2], [0.2, np.nan], equal_nan=True)
    np.testing.assert_allclose(p[1, 2], [0.3, np.nan], equal_nan=True)
    np.testing.assert_equal(p[0, 0], [0])
    np.testing.assert_equal(p[1, 0], [1])
    assert len(p[0, 1]) == 0
    _, _, single = _composed_psi(a, "A", "ct", transcripts=["t1"], replicate_col="donor")
    np.testing.assert_equal(single[0, 0], p[1, 2])
    ids, groups, v = _composed_psi(
        a, "A", "ct", transcripts=["t2", "t1"], visible_groups=["H", "unused", "G"]
    )
    np.testing.assert_allclose(v, [[0, np.nan, 0.2], [1, np.nan, 0.3]], equal_nan=True)
    pd.testing.assert_frame_equal(a.to_df(), old)
    assert a.is_view == view


@pytest.mark.parametrize(
    ("estimator", "pooled", "by_donor"),
    [
        ("pseudobulk", 4 / 13, [0.25, 1.0]),
        ("coverage-weighted", 4 / 13, [0.25, 1.0]),
        ("cell-mean", (0.5 + 0.2 + 1) / 3, [0.35, 1]),
        ("cell-median", 0.5, [0.35, 1]),
        ("dirichlet", 4.5 / 14.5, [3.5 / 13.5, 1.5 / 2.5]),
    ],
)
def test_estimators_distinguish_cells_and_donors(estimator, pooled, by_donor):
    a = counts()
    a.X = np.array([[1, 1, 0, 90], [2, 4, 4, 90], [1, 0, 0, 100], [0, 0, 0, 0]])
    a.obs["ct"] = "G"
    a.obs["donor"] = ["large", "large", "small", "large"]
    kwargs = dict(transcripts=["t1"], estimator=estimator)
    _, _, v = _composed_psi(a, "A", "ct", **kwargs)
    # Pooled sum is 4/(2+10+1). The Dirichlet prior includes all three isoforms.
    np.testing.assert_allclose(v, [[pooled]])
    _, _, d = _composed_psi(a, "A", "ct", replicate_col="donor", **kwargs)
    np.testing.assert_allclose(d[0, 0], by_donor)


def test_expression_uses_full_libraries_and_counts_layer():
    a = counts(sparse.csr_matrix)
    a.layers["counts"] = a.X.copy()
    a.X = sparse.csr_matrix(a.shape)
    actual = _gene_cp10k(a, "A", ["H", "absent", "G"], "ct", layer="counts")
    np.testing.assert_allclose(actual, [10000, np.nan, (1000 + 100 + 0) / 3], equal_nan=True)
    a.obs["library"] = [100, 1000, 77, 1]
    sub = a[:, :3]
    np.testing.assert_allclose(
        _gene_cp10k(sub, "A", ["H", "absent", "G"], "ct", layer="counts", library_size_col="library"),
        actual,
        equal_nan=True,
    )
    with pytest.raises(ValueError, match="library_size_col"):
        _gene_cp10k(sub, "A", ["G"], "ct")
    a.obs["library"] = [1, 1, 1, 1]
    with pytest.raises(ValueError, match="at least"):
        _gene_cp10k(a, "A", ["G"], "ct", layer="counts", library_size_col="library")
    a.obs["library"] = [100, 1000, 0, 1]
    np.testing.assert_allclose(
        _gene_cp10k(a, "A", ["G"], "ct", layer="counts", library_size_col="library"), [550]
    )


@pytest.mark.parametrize("kind", [np.asarray, sparse.csr_matrix, sparse.csc_matrix])
def test_single_transcript_gene_uses_each_cells_own_library(kind):
    a = counts(kind)
    expected = 10000 * np.mean([90 / 100, 990 / 1000, 77 / 77])
    np.testing.assert_allclose(_gene_cp10k(a, "B", ["G", "H"], "ct"), [expected, 0])
    np.testing.assert_allclose(_compute_gex_vals(a, "B", ["G", "H"], "ct"), [expected, 0])


def test_ties_metadata_and_invalid_inputs():
    a = counts()
    a.X[:, :3] = 1
    assert _composed_psi(a, "A", "ct", top_n=2)[0] == ["t1", "t2"]
    for kw, match in [
        ({"transcripts": ["t1", "other"]}, "do not belong"),
        ({"transcripts": ["t1", "t1"]}, "distinct"),
        ({"visible_groups": ["H", "H"]}, "distinct"),
        ({"replicate_col": "missing"}, "nonmissing"),
        ({"gene_col": "missing"}, "Missing"),
        ({"estimator": "unknown"}, "estimator"),
    ]:
        with pytest.raises(ValueError, match=match):
            _composed_psi(a, "A", "ct", **kw)
    a.obs.loc["b", "donor"] = None
    with pytest.raises(ValueError, match="nonmissing"):
        _composed_psi(a, "A", "ct", replicate_col="donor")
    a.X = a.X.astype(float)
    for value in [-1, np.nan, np.inf]:
        a.X[0, 0] = value
        with pytest.raises(ValueError, match="nonnegative"):
            _composed_psi(a, "A", "ct")
    a.var_names = ["t1", "t1", "t3", "other"]
    with pytest.raises(ValueError, match="unique"):
        _composed_psi(a, "A", "ct")


def test_sparse_atlas_never_materializes_full_matrix(monkeypatch):
    x = sparse.random(2000, 3000, density=0.001, format="csr", random_state=8)
    a = ad.AnnData(
        x,
        obs=pd.DataFrame(
            {"ct": ["x", "y"] * 1000, "donor": np.arange(2000) % 7}, index=[str(i) for i in range(2000)]
        ),
        var=pd.DataFrame({"geneId": ["A"] * 7 + ["B"] * 2993}, index=[str(i) for i in range(3000)]),
    )
    original = sparse.csr_matrix.toarray

    def bounded(matrix, *args, **kwargs):
        assert matrix.shape[1] <= 7
        return original(matrix, *args, **kwargs)

    monkeypatch.setattr(sparse.csr_matrix, "toarray", bounded)
    assert _composed_psi(a, "A", "ct", replicate_col="donor")[2].replicates
    assert _composed_psi(a, "A", "ct", estimator="cell-median")[2].shape == (2, 2)
    assert np.isfinite(_gene_cp10k(a, "A", ["x", "y"], "ct")).all()


def test_invalid_other_gene_count_in_gex_denominator():
    a = counts(sparse.csr_matrix)
    a.X[0, -1] = -1
    with pytest.raises(ValueError, match="nonnegative"):
        _gene_cp10k(a, "A", ["G"], "ct")
