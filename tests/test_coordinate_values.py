"""Verify point colours against the count and usage tables, independently of Scanpy."""

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

import allos as al
from allos._coordinates import coordinates, plot_values


@pytest.fixture
def panel():
    counts = np.array(
        [[9, 0, 1, 10], [0, 2, 0, 2], [0, 0, 4, 0], [0, 0, 0, 6], [0, 0, 0, 0], [1, 1, 0, 3]]
    )
    obs = pd.DataFrame({"region": ["A", "A", "B", "B", "B", None]}, index=list("abcdef"))
    var = pd.DataFrame(
        {"gene_symbol": ["Clta", "Clta", "Clta", "Pkm"]}, index=["tx.1", "tx.2", "novel", "p"]
    )
    return ad.AnnData(obs=obs, var=var, layers={"counts": sparse.csr_matrix(counts)})


def test_coordinate_keys_and_first_two_components(panel):
    xyz = np.arange(18).reshape(6, 3)
    panel.obsm["X_umap"] = xyz
    panel.obsm["spatial"] = pd.DataFrame(xyz[:, :2], index=panel.obs_names)
    panel.obsm["X_pca"] = sparse.csr_matrix(xyz)
    for basis in ("umap", "X_umap", "spatial", "pca"):
        xy = coordinates(panel, basis)
        np.testing.assert_array_equal(xy, xyz[:, :2])
        xy *= -1
    panel.obsm["umap"] = -xyz
    np.testing.assert_array_equal(coordinates(panel, "umap"), -xyz[:, :2])
    np.testing.assert_array_equal(panel.obsm["X_umap"], np.arange(18).reshape(6, 3))


def test_invalid_coordinates_and_metrics(panel):
    with pytest.raises(ValueError, match="umap"):
        coordinates(panel, "umap")
    for coords in (np.ones((6, 1)), np.full((6, 2), np.nan), np.full((6, 2), "x")):
        panel.obsm["spatial"] = coords
        with pytest.raises(ValueError, match="spatial"):
            coordinates(panel, "spatial")
    with pytest.raises(ValueError, match="metric"):
        plot_values(panel, "Clta", metric="fraction")
    for cutoff in (True, False, 0, 1.5):
        with pytest.raises(ValueError, match="min_gene_counts"):
            plot_values(panel, "Clta", metric="psi", min_gene_counts=cutoff)
    with pytest.raises(ValueError, match="psi"):
        plot_values(panel, "Clta", metric="counts", min_gene_counts=2)


@pytest.mark.parametrize("matrix", [np.asarray, sparse.csr_matrix, sparse.csc_matrix])
def test_full_denominators_and_coverage(panel, matrix):
    panel.layers["umi"] = matrix(panel.layers.pop("counts").toarray())
    panel.X = np.full(panel.shape, 0.125)
    options = dict(transcripts=["tx.2", "tx.1"], top_n=1, layer="umi")
    data, psi = plot_values(panel, "Clta", metric="psi", min_gene_counts=2, **options)
    assert data.ids == options["transcripts"]
    np.testing.assert_allclose(
        psi, [[0, 0.9], [1, 0], [0, 0], [np.nan] * 2, [np.nan] * 2, [0.5, 0.5]]
    )
    _, scaled = plot_values(panel, "Clta", metric="cp10k", **options)
    np.testing.assert_allclose(
        scaled, [[0, 4500], [5000, 0], [0, 0], [0, 0], [np.nan] * 2, [2000, 2000]]
    )
    with pytest.raises(ValueError, match="full-library"):
        plot_values(panel[:, :3], "Clta", metric="cp10k", **options)
    with pytest.raises(ValueError, match="counts"):
        plot_values(panel, "Clta")


def test_same_top_n_in_tables_and_maps_with_per_observation_values(panel):
    for groupby in (None, "region"):
        data, counts = plot_values(panel, "Clta", groupby=groupby)
        table = al.get.isoform_usage(panel, "Clta", groupby=groupby, top_n=2)
        assert data.ids == table.transcript_id.unique().tolist()
        assert data.ids == (["tx.2", "tx.1"] if groupby is None else ["novel", "tx.1"])
        # The final cell has no region label but still receives a colour.
        np.testing.assert_array_equal(counts, panel[:, data.ids].layers["counts"].toarray())
    data, values = plot_values(panel, "Clta", top_n=None, metric="psi")
    assert data.ids == ["tx.1", "tx.2", "novel"]
    np.testing.assert_allclose(
        values, al.get.isoform_usage(panel, "Clta").psi.to_numpy().reshape(6, 3)
    )


def test_sparse_cp10k_only_densifies_selected_columns_once(panel, monkeypatch):
    sizes = []
    original = sparse.csr_matrix.toarray

    def track(matrix, *args, **kwargs):
        sizes.append(matrix.shape)
        return original(matrix, *args, **kwargs)

    monkeypatch.setattr(sparse.csr_matrix, "toarray", track)
    plot_values(panel, "Clta", metric="cp10k", top_n=1)
    assert sizes == [(panel.n_obs, 1)]


def test_missing_input_columns_are_distinct_from_zero(panel):
    with pytest.warns(UserWarning, match="panels"):
        joined = al.concat({"partial": panel[:2, [0, 1, 3]], "full": panel[:2]}, label="batch")
    with pytest.warns(UserWarning, match="Padded zeros"):
        _, counts = plot_values(joined, "Clta", transcripts=["novel", "tx.1"])
        _, detected = plot_values(joined, "Clta", transcripts=["novel", "tx.1"], metric="detection")
        _, scaled = plot_values(joined, "Clta", transcripts="novel", metric="cp10k")
        # An absent sibling also affects a shared transcript's PSI.
        _, psi = plot_values(joined, "Clta", transcripts="tx.1", metric="psi")
    np.testing.assert_allclose(counts, [[np.nan, 9], [np.nan, 0], [1, 9], [0, 0]])
    np.testing.assert_allclose(detected, [[np.nan, 1], [np.nan, 0], [1, 1], [0, 0]])
    np.testing.assert_allclose(scaled[:, 0], [np.nan, np.nan, 500, 0])
    np.testing.assert_allclose(psi[:, 0], [np.nan, np.nan, 0.9, 0])
