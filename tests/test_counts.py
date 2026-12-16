"""Public matrix constructors and count storage conventions."""

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

import allos as al


def table():
    return pd.DataFrame([[2, 0, 3], [0, 0, 1]], index=["b", "a"], columns=["tx.2", "tx.1", "novel"])


def transcripts():
    return pd.DataFrame({"gene_symbol": ["Myl6", "Myl6", "Clta"]}, index=table().columns)


def test_label_alignment_and_ownership():
    frame = table()
    cells = pd.DataFrame({"age": [5, 14]}, index=["a", "b"])
    genes = transcripts().iloc[::-1]
    obj = al.io.from_counts(frame, obs=cells, var=genes, sample="s1")
    assert obj.obs_names.tolist() == ["b", "a"]
    assert obj.obs["age"].tolist() == [14, 5]
    assert obj.obs["sample"].tolist() == ["s1", "s1"]
    assert obj.var_names.equals(frame.columns)
    pd.testing.assert_frame_equal(obj.var, transcripts())
    assert obj[:, obj.var["gene_symbol"] == "Myl6"].layers["counts"].sum() == 2
    assert "sample" not in cells
    np.testing.assert_array_equal(obj.X.toarray(), frame)
    obj.X.data[:] = 0
    np.testing.assert_array_equal(obj.layers["counts"].toarray(), frame)
    obj.layers["counts"].data[:] = 0
    assert frame.to_numpy().sum() == 6


def test_symbols_required_for_import_but_not_inspection():
    source = ad.AnnData(table())
    assert al.io.inspect_counts(source).loc["X", "valid_values"]
    with pytest.raises(ValueError, match="gene_symbol"):
        al.io.from_counts(table())
    with pytest.raises(ValueError, match="gene_symbol"):
        al.io.from_anndata(source)


@pytest.mark.parametrize("bad", [None, "", "  ", 12])
def test_every_transcript_needs_a_symbol(bad):
    var = transcripts().assign(gene_symbol=["Myl6", bad, "Clta"])
    with pytest.raises(ValueError, match="gene_symbol"):
        al.io.from_counts(table(), var=var)


@pytest.mark.parametrize("key", ["gene_id", "geneId"])
def test_legacy_symbol_column_is_explicit_and_input_is_unchanged(key):
    legacy = transcripts().rename(columns={"gene_symbol": key})
    source = ad.AnnData(table(), var=legacy.copy())
    ready = al.io.from_anndata(source, gene_symbols=key)
    pd.testing.assert_frame_equal(ready.var, transcripts())
    pd.testing.assert_frame_equal(source.var, legacy)


def test_gene_map_uses_transcript_ids_and_preserves_stable_ids():
    stable = ["ENSMUSG00000090841", "ENSMUSG00000090841", "ENSMUSG00000028478"]
    ids = pd.DataFrame({"gene_id": stable}, index=table().columns)
    symbols = transcripts()["gene_symbol"].iloc[::-1]
    with pytest.raises(ValueError, match="gene_symbol"):
        al.io.from_counts(table(), var=ids)
    with pytest.raises(ValueError, match="Ensembl IDs"):
        al.io.from_counts(table(), var=ids, gene_symbols="gene_id")
    for mapping in (symbols, symbols.to_dict()):
        ready = al.io.from_counts(table(), var=ids, gene_symbols=mapping)
        pd.testing.assert_frame_equal(ready.var, ids.assign(gene_symbol=symbols))
    for invalid in (symbols.iloc[1:], pd.concat([symbols, symbols.iloc[:1]])):
        with pytest.raises(ValueError):
            al.io.from_counts(table(), gene_symbols=invalid)
    with pytest.raises(ValueError):
        al.io.from_counts(table(), var=transcripts(), gene_symbols=symbols.replace("Myl6", "Pkm"))


@pytest.mark.parametrize(
    "kind", [np.asarray, sparse.coo_matrix, sparse.csc_array, sparse.csr_matrix]
)
def test_unlabelled_matrix(kind):
    frame = table()
    x = kind(frame.to_numpy(dtype=np.float32))
    obj = al.io.from_counts(x, obs=pd.DataFrame(index=frame.index), var=transcripts())
    assert sparse.isspmatrix_csr(obj.layers["counts"])
    np.testing.assert_array_equal(obj.layers["counts"].toarray(), frame)
    obj.X.data.fill(0)
    assert x.sum() == obj.layers["counts"].sum() == 6


def test_sparse_dataframe_with_zeros():
    frame = table().astype(pd.SparseDtype("int64", 0))
    assert al.io.from_counts(frame, var=transcripts()).layers["counts"].sum() == 6
    frame = table() * 0
    assert al.io.from_counts(frame, var=transcripts()).layers["counts"].nnz == 0


@pytest.mark.parametrize("bad", [np.nan, np.inf, -1, 0.125])
def test_invalid_values_even_late_in_sparse_data(bad):
    x = sparse.csr_matrix(np.ones((300, 1000)))
    x.data[-1] = bad
    var = pd.DataFrame({"gene_symbol": "Myl6"}, index=range(1000))
    with pytest.raises(ValueError, match="finite|nonnegative|Fractional"):
        al.io.from_counts(x, obs=pd.DataFrame(index=range(300)), var=var)


def test_repeated_coordinates_cannot_overflow_or_cancel():
    x = sparse.coo_matrix(([1, 2], ([0, 0], [0, 0])), shape=(1, 1))
    with pytest.raises(ValueError, match="Duplicate sparse"):
        al.io.from_counts(x, obs=pd.DataFrame(index=["a"]), var=transcripts().iloc[:1])


def test_metadata_checks():
    frame = table()
    with pytest.raises(ValueError, match="indexed obs and var"):
        al.io.from_counts(frame.to_numpy())
    with pytest.raises(ValueError, match="orientation"):
        al.io.from_counts(
            frame.to_numpy().T,
            obs=pd.DataFrame(index=frame.index),
            var=transcripts(),
        )
    with pytest.raises(ValueError, match="labels"):
        al.io.from_counts(frame, obs=pd.DataFrame(index=["b", "c"]), var=transcripts())
    with pytest.raises(ValueError, match="conflicts"):
        al.io.from_counts(
            frame,
            obs=pd.DataFrame({"sample": ["x", "y"]}, index=frame.index),
            var=transcripts(),
            sample="y",
        )
    for labels in [["a", "a"], [None, "a"], [" ", "a"], ["1", 1]]:
        with pytest.raises(ValueError):
            al.io.from_counts(frame.set_axis(labels), var=transcripts())
    with pytest.raises(ValueError, match="Duplicate"):
        al.io.from_counts(frame.set_axis(["x", "y", "x"], axis=1), var=transcripts())
    with pytest.raises(ValueError, match="numeric"):
        al.io.from_counts(frame.astype(str), var=transcripts())


def test_existing_normalised_object_and_count_layer(tmp_path):
    source = ad.AnnData(np.log1p(table()), var=transcripts())
    source.layers["counts"] = sparse.csc_matrix(table().to_numpy())
    source.layers["other"] = np.ones(source.shape)
    source.obsm["spatial"] = np.array([[1, 2], [4, 5]])
    source.uns["spatial"] = {"section": "CBS1"}
    report = al.io.inspect_counts(source)
    assert not report.loc["X", "valid_values"]
    assert report.loc["layers['counts']", "valid_values"]
    obj = al.io.from_anndata(source)
    assert "other" not in obj.layers
    np.testing.assert_array_equal(obj.X, source.X)
    np.testing.assert_array_equal(obj.layers["counts"].toarray(), table())
    obj.X[:] = 0
    obj.obs["sample"] = "new"
    obj.obsm["spatial"][0] = 0
    obj.uns["spatial"]["section"] = "local"
    assert source.X.sum() > 0 and "sample" not in source.obs
    assert source.obsm["spatial"][0, 0] == 1
    assert source.uns["spatial"]["section"] == "CBS1"
    path = tmp_path / "counts.h5ad"
    obj.write_h5ad(path)
    restored = ad.read_h5ad(path)
    assert restored.X.sum() == 0
    np.testing.assert_array_equal(restored.layers["counts"].toarray(), table())
    obj.layers["counts"].data[:] = 0
    assert source.layers["counts"].sum() == 6


def test_only_the_requested_layer_is_used():
    original = ad.AnnData(table(), var=transcripts())
    original.layers["counts"] = np.full(original.shape, 0.4)
    original.layers["umi"] = np.array([[4, 3, 2], [0, 2, 1]])
    with pytest.raises(ValueError, match="Fractional"):
        al.io.from_anndata(original)
    assert al.io.from_anndata(original, layer="X").layers["counts"].sum() == 6
    assert al.io.from_anndata(original, layer="umi").layers["counts"].sum() == 12
    with pytest.raises(KeyError, match="Unknown layer"):
        al.io.from_anndata(original, layer="typo")
    with pytest.raises(ValueError, match="No raw"):
        al.io.from_anndata(original, use_raw=True)
    with pytest.raises(ValueError, match="either"):
        al.io.from_anndata(original, use_raw=True, layer="umi")


def test_raw_snapshot_has_its_own_feature_axis():
    full = ad.AnnData(table(), var=transcripts())
    full.var["tx"] = ["A.1", "B.3", "C.2"]
    full.raw = full.copy()
    full.var["gene_symbol"] = "Pkm"
    view = full[:, ["tx.1"]]
    report = al.io.inspect_counts(view)
    assert report.loc["raw.X", "n_vars"] == 3
    assert report.loc["X", "n_vars"] == 1
    obj = al.io.from_anndata(view, use_raw=True, transcript_key="tx")
    assert obj.var_names.tolist() == ["A.1", "B.3", "C.2"]
    assert obj.var["gene_symbol"].tolist() == ["Myl6", "Myl6", "Clta"]
    assert obj.raw is None
    np.testing.assert_array_equal(obj.layers["counts"].toarray(), table())
    assert view.var_names.tolist() == ["tx.1"]
    with pytest.raises(KeyError, match="selected feature table"):
        al.io.from_anndata(view, use_raw=True, transcript_key="missing")


@pytest.mark.parametrize("matrix_type", [np.asarray, sparse.csr_matrix, sparse.csc_matrix])
def test_inspect_and_convert_backed(tmp_path, matrix_type):
    original = ad.AnnData(
        matrix_type(table().to_numpy()),
        obs=pd.DataFrame(index=table().index),
        var=transcripts(),
    )
    path = tmp_path / "test.h5ad"
    original.write_h5ad(path)
    source = ad.read_h5ad(path, backed="r")
    try:
        assert al.io.inspect_counts(source).loc["X", "valid_values"]
        copy = al.io.from_anndata(source)
    finally:
        source.file.close()
    assert not copy.isbacked
    np.testing.assert_array_equal(copy.layers["counts"].toarray(), table())


@pytest.mark.parametrize("full_section", [True, False])
def test_spatial_working_matrix_can_change(full_section):
    data = al.datasets.mouse_spatial(full_section=full_section)
    initial = data.X.copy()
    data.X.data[:] = 0
    assert data.layers["counts"].sum() > 0
    assert (data.layers["counts"] != initial).nnz == 0


def test_ambiguous_sources_need_a_choice():
    old = ad.AnnData(table(), var=transcripts())
    old.layers["umi"] = old.X * 2
    with pytest.raises(ValueError, match="Choose the count source"):
        al.io.from_anndata(old)
    assert al.io.from_anndata(old, layer="X").layers["counts"].sum() == 6
    assert al.io.from_anndata(old, layer="umi").layers["counts"].sum() == 12


def test_normalisation_metadata_stays_with_working_matrix():
    old = ad.AnnData(table(), var=transcripts())
    old.raw = old.copy()
    old.layers["counts"] = old.X.copy()
    old.X = np.log1p(old.X)
    old.uns["log1p"] = {"base": None}
    old.obsp["connectivities"] = sparse.eye(old.n_obs, format="csr")
    old.uns["neighbors"] = {"connectivities_key": "connectivities"}
    new = al.io.from_anndata(old)
    assert new.uns["log1p"] == {"base": None}
    key = new.uns["neighbors"]["connectivities_key"]
    assert key in new.obsp
    new.obsp[key].data[:] = 0
    assert old.obsp[key].sum() == old.n_obs
    restored = al.io.from_anndata(old, use_raw=True)
    assert "log1p" not in restored.uns
    assert "log1p" in old.uns
    np.testing.assert_array_equal(restored.X.toarray(), table())
