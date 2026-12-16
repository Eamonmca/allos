"""Counts, panel provenance and downstream access through the public join."""

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

import allos as al


@pytest.fixture
def samples():
    return {key: al.datasets.mouse_e18(key) for key in ("s190", "s951")}


@pytest.mark.parametrize(
    "join, features, total, myl6", [("outer", 34, 19632, 2840), ("inner", 27, 19597, 2836)]
)
def test_e18_join_preserves_counts_and_panel_membership(samples, join, features, total, myl6):
    a, b = samples.values()
    a.X.data.fill(0)
    with pytest.warns(UserWarning, match="Transcript panels differ"):
        result = al.concat(samples, join=join)
    assert result.shape == (1141, features) and result.obs_names.is_unique
    counts = result.layers["counts"]
    assert sparse.isspmatrix_csr(counts) and counts.dtype.kind in "iu"
    assert counts.sum() == total and (counts != result.X).nnz == 0
    assert result.uns["allos"]["concat_label"] == "sample"
    measured = result.varm["allos_measured"]
    assert measured.columns.tolist() == list(samples) and measured.dtypes.eq(bool).all()
    assert result.var.gene_symbol.tolist() == b.var.loc[result.var_names, "gene_symbol"].tolist()
    for key, source in samples.items():
        obs = result.obs[result.obs["sample"] == key]
        assert obs.barcode.tolist() == source.obs_names.tolist()
        assert obs.index.tolist() == (source.obs_names + "-" + key).tolist()
        np.testing.assert_array_equal(measured[key], result.var_names.isin(source.var_names))
        shared = result.var_names.intersection(source.var_names)
        actual = result[obs.index, shared].layers["counts"]
        assert (actual != source[:, shared].layers["counts"]).nnz == 0
    if join == "outer":
        copied = al.io.from_anndata(result)
        pd.testing.assert_frame_equal(copied.varm["allos_measured"], measured)
        with pytest.warns(UserWarning, match="Padded zeros"):
            usage = al.get.isoform_usage(copied, "Myl6", groupby="sample")
    else:
        usage = al.get.isoform_usage(result, "Myl6", groupby="sample")
    assert usage.groupby("sample", observed=True).transcript_count.sum().to_dict() == {
        "s190": 595,
        "s951": myl6,
    }
    result.X.data.fill(0)
    assert counts.sum() == total and a.X.sum() == 0 and "sample" not in a.obs


def test_preannotated_custom_layer_roundtrip(samples, tmp_path, monkeypatch):
    for data in samples.values():
        data.layers["umi"] = data.layers.pop("counts")
        data.X = None
        with pytest.warns(UserWarning, match="Matched"):
            al.pp.annotate_transcripts(data, al.datasets.mouse_gtf())

    def reject_dense(*args, **kwargs):
        pytest.fail("Joining sparse counts must not expand the matrix")

    with monkeypatch.context() as patch:
        patch.setattr(sparse.csr_matrix, "toarray", reject_dense)
        patch.setattr(sparse.csc_matrix, "toarray", reject_dense)
        with pytest.warns(UserWarning, match="Transcript panels differ"):
            result = al.concat(samples, label="batch", layer="umi", index_unique=":")
    result.write_h5ad(tmp_path / "joined.h5ad")
    saved = ad.read_h5ad(tmp_path / "joined.h5ad")
    assert saved.layers["counts"].sum() == 19632
    assert saved.uns["allos"]["concat_label"] == "batch"
    assert saved.obs_names[0].endswith(":s190") and saved.obs.batch.iloc[-1] == "s951"
    assert saved.varm["allos_measured"].sum().to_dict() == {"s190": 27, "s951": 34}
    assert al.get.transcripts(saved).get_transcript_length("ENSMUST00000164181.1") == 665


def test_reject_ambiguous_cells_and_empty_panel(samples):
    a, b = samples.values()
    with pytest.raises(ValueError, match="index_unique|barcode|unique"):
        al.concat(samples, index_unique=None)
    with pytest.raises(ValueError, match="common|shared|overlap|empty"):
        al.concat({"a": a[:, :1], "b": a[:, 1:]}, join="inner")
    b.obs["sample"] = "other"
    with pytest.raises(ValueError, match="sample"):
        al.concat(samples)


def test_obs_union_spatial_and_qc_refresh(tmp_path):
    a = al.datasets.mouse_e18("s190")[:4].copy()
    b = al.datasets.mouse_e18("s190")[4:8, :25].copy()
    a.obs["donor"] = "D1"
    a.obs["library"] = "a"
    a.obsm["spatial"] = np.arange(8).reshape(4, 2)
    with pytest.raises(ValueError, match="spatial"):
        al.concat({"a": a, "b": b}, label="library")
    b.obsm["spatial"] = a.obsm["spatial"] + 10
    al.pp.calculate_qc_metrics(a, inplace=True)
    with pytest.warns(UserWarning, match="panels"):
        joined = al.concat({"a": a, "b": b}, label="library", join="inner", index_unique=None)
    assert joined.obs_names.equals(a.obs_names.append(b.obs_names))
    assert joined.obs.donor.isna().sum() == 4
    np.testing.assert_array_equal(joined.obsm["spatial"][4:], b.obsm["spatial"])
    np.testing.assert_array_equal(joined.obs.allos_total_counts, joined.X.sum(axis=1).A1)
    joined.write_h5ad(tmp_path / "section.h5ad")
