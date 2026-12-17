"""One observation match for both metadata and embeddings."""

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

import allos as al


@pytest.fixture
def pair():
    obs = pd.DataFrame(
        {"sample": ["a", "a", "b"], "barcode": ["AA", "BB", "AA"], "keep": [1, 2, 3]},
        index=["lr-a", "lr-b", "lr-c"],
    )
    counts = sparse.csr_matrix([[2], [0], [8]])
    target = ad.AnnData(
        np.zeros((3, 1)),
        obs=obs,
        var=pd.DataFrame({"gene_symbol": ["Clta"]}, index=["tx1"]),
        layers={"counts": counts},
    )
    source = ad.AnnData(
        obs=pd.DataFrame(
            {
                "sample": pd.Categorical(["b", "a", "b"]),
                "barcode": ["AA", "AA", "CC"],
                "cell_type": pd.Categorical(["glia", "neuron", "other"], ordered=True),
                "flag": [False, True, True],
                "donor": [2**54 + 1, 2, 3],
            },
            index=["sr-c", "sr-a", "sr-extra"],
        )
    )
    source.obsm["X_umap"] = np.arange(6, dtype=np.float32).reshape(3, 2)
    return target, source


def test_transfer_partial_match_preserves_counts_and_roundtrips(pair, tmp_path):
    target, source = pair
    before = target.copy()
    source.obsm["X_pca"] = sparse.csr_matrix(np.arange(12).reshape(3, 4))
    with pytest.warns(UserWarning, match="Matched 2 of 3"):
        matched = al.pp.transfer_obs(
            target,
            source,
            on=["sample", "barcode"],
            columns=["cell_type", "flag", "donor"],
            obsm=["X_umap", "X_pca"],
        )
    np.testing.assert_array_equal(matched, [True, False, True])
    pd.testing.assert_frame_equal(target.obs[before.obs.columns], before.obs)
    pd.testing.assert_frame_equal(target.var, before.var)
    assert (target.layers["counts"] != before.layers["counts"]).nnz == 0
    np.testing.assert_array_equal(target.X, before.X)
    assert target[matched].obs_names.tolist() == ["lr-a", "lr-c"]

    target.write_h5ad(tmp_path / "transferred.h5ad")
    restored = ad.read_h5ad(tmp_path / "transferred.h5ad")
    assert restored.obs.cell_type.dtype == source.obs.cell_type.dtype
    assert restored.obs.cell_type[matched].tolist() == ["neuron", "glia"]
    assert restored.obs.flag[matched].tolist() == [True, False]
    assert restored.obs.donor[matched].tolist() == [2, 2**54 + 1]
    assert restored.obs.loc["lr-b", ["cell_type", "flag", "donor"]].isna().all()
    np.testing.assert_equal(restored.obsm["X_umap"], [[2, 3], [np.nan, np.nan], [0, 1]])
    assert sparse.issparse(restored.obsm["X_pca"])
    pca = restored.obsm["X_pca"].toarray()
    assert np.isnan(pca[1]).all()
    np.testing.assert_array_equal(pca[matched], [[4, 5, 6, 7], [0, 1, 2, 3]])


def test_by_name_and_embedding_only(pair):
    target, source = pair
    source.obs_names = target.obs_names[::-1]
    source.obs.loc["lr-b", "cell_type"] = None
    source.obsm["spatial"] = pd.DataFrame(
        source.obsm["X_umap"], columns=["x", "y"], index=source.obs_names
    )
    matched = al.pp.transfer_obs(target, source, columns="cell_type")
    assert matched.all() and pd.isna(target.obs.loc["lr-b", "cell_type"])
    assert not target.obsm and "donor" not in target.obs
    result = al.pp.transfer_obsm(target, source, key="spatial")
    np.testing.assert_array_equal(result, matched)
    pd.testing.assert_frame_equal(target.obsm["spatial"], source.obsm["spatial"].iloc[::-1])
    target.obsm["spatial"].iloc[0, 0] = 90
    target.obs.loc["lr-c", "cell_type"] = "other"
    assert source.obsm["spatial"].iloc[-1, 0] == 4 and source.obs.cell_type.iloc[0] == "glia"


def test_invalid_requests_leave_no_partial_writes(pair):
    target, source = pair
    source.obs_names = target.obs_names
    source.obsm["bad"] = np.ones((3, 2, 2))
    for options in (
        {"obsm": "absent"},
        {"obsm": ["X_umap", "bad"]},
        {"on": "barcode"},
        {"on": "unknown"},
    ):
        with pytest.raises(ValueError):
            al.pp.transfer_obs(target, source, columns="flag", **options)
        assert "flag" not in target.obs and not target.obsm
    target.obsm["X_umap"] = np.zeros((3, 2))
    with pytest.raises(ValueError, match="overwrite"):
        al.pp.transfer_obs(target, source, columns="flag", obsm="X_umap")
    assert "flag" not in target.obs and not target.obsm["X_umap"].any()
    al.pp.transfer_obsm(target, source, key="X_umap", overwrite=True)
    target.obsm["X_umap"][0, 0] = 9
    assert source.obsm["X_umap"][0, 0] == 0


@pytest.mark.parametrize("side", [0, 1])
def test_bad_keys_are_rejected_on_either_side(pair, side):
    target, source = pair
    options = dict(columns="cell_type", on=["sample", "barcode"])
    for value in (None, " ", "AA"):
        pair[side].obs.iloc[-1 if side else 1, 1] = value
        with pytest.raises(ValueError, match="Missing|Duplicate"):
            al.pp.transfer_obs(target, source, **options)
    assert "cell_type" not in target.obs


def test_no_implicit_matching_or_replacement(pair):
    target, source = pair
    with pytest.raises(ValueError, match="No matching"):
        al.pp.transfer_obs(target, source, columns="donor")
    with pytest.raises(ValueError, match="view"):
        al.pp.transfer_obs(target[:2], source, columns="donor")
    with pytest.raises(ValueError, match="Select"):
        al.pp.transfer_obs(target, source)
    with pytest.raises(ValueError, match="matching keys"):
        al.pp.transfer_obs(
            target, source, on=["sample", "barcode"], columns="barcode", overwrite=True
        )
    source.obsm["unassigned"] = np.ones((3, 2))
    with pytest.raises(ValueError, match="Allos data"):
        al.pp.transfer_obsm(target, source, key="unassigned")


def test_all_missing_labels_and_index_conflict(tmp_path):
    source = ad.AnnData(obs=pd.DataFrame({"label": ["x", None], "id": [1, 2]}, index=["a", "b"]))
    target = ad.AnnData(obs=pd.DataFrame(index=pd.Index(["b", "c"], name="id")))
    with pytest.raises(ValueError, match="id"):
        al.pp.transfer_obs(target, source, columns="id")
    with pytest.warns(UserWarning, match="Matched 1 of 2"):
        matched = al.pp.transfer_obs(target, source, columns="label")
    np.testing.assert_array_equal(matched, [True, False])
    target.write_h5ad(tmp_path / "empty.h5ad")
    assert ad.read_h5ad(tmp_path / "empty.h5ad").obs["label"].isna().all()
