"""Public usage tables from raw counts, without Matplotlib or a GTF."""

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

import allos as al


@pytest.fixture
def brain():
    obs = pd.DataFrame(
        {
            "region": ["Ctx", "Ctx", "Ctx", "Ctx", "Hip", "Zero", None],
            "sample": ["a", "a", "b", None, "b", "a", "a"],
        },
        index=list("cbadefg"),
    )
    counts = pd.DataFrame(
        {
            "tx.2": [1, 2, 0, 0, 1, 0, 0],
            "tx.1": [3, 0, 1, 0, 0, 0, 9],
            "novel": [6, 0, 0, 2, 0, 0, 0],
            "other": [0, 2, 2, 2, 2, 2, 2],
        },
        index=obs.index,
    )
    legacy = ad.AnnData(counts, obs=obs)
    legacy.var["gene_id"] = ["Clta", "Clta", "Clta", "Pkm"]
    obj = al.io.from_anndata(legacy, gene_symbols="gene_id")
    obj.X = np.log1p(counts.to_numpy())
    return obj


def test_per_observation_preserves_order_zeros_and_input(brain):
    before = brain.copy()
    table = al.get.isoform_usage(brain, gene="Clta")
    assert len(table) == 3 * brain.n_obs
    assert table["transcript_id"].unique().tolist() == ["tx.2", "tx.1", "novel"]
    tx = table[table["transcript_id"] == "tx.2"]
    assert tx["obs_name"].tolist() == brain.obs_names.tolist()
    np.testing.assert_allclose(tx["psi"], [0.1, 1, 0, 0, 1, np.nan, 0])
    pd.testing.assert_frame_equal(brain.obs, before.obs)
    pd.testing.assert_frame_equal(brain.var, before.var)
    np.testing.assert_array_equal(brain.X, before.X)
    assert set(brain.layers) == set(before.layers)
    assert (brain.layers["counts"] != before.layers["counts"]).nnz == 0


@pytest.mark.parametrize("matrix", [np.asarray, sparse.csr_matrix, sparse.csc_matrix])
def test_pooled_table_keeps_full_gene_denominator(brain, matrix):
    brain.var["gene_id"] = ["G1", "G1", "G1", "G2"]
    brain.layers["umi"] = matrix(brain.layers.pop("counts").toarray().astype("float32"))
    table = al.get.isoform_usage(
        brain,
        "G1",
        groupby="region",
        layer="umi",
        groups=["Hip", "Ctx"],
        transcripts=["novel", "tx.2"],
    )
    assert table["gene_symbol"].eq("Clta").all()
    assert table["region"].unique().tolist() == ["Hip", "Ctx"]
    assert table["transcript_count"].dtype.kind in "iu" and table["gene_count"].dtype.kind in "iu"
    ctx = table[table["region"] == "Ctx"]
    assert ctx["transcript_id"].tolist() == ["novel", "tx.2"]
    assert ctx["transcript_count"].tolist() == [8, 3]
    assert ctx["gene_count"].tolist() == [15, 15]
    np.testing.assert_allclose(ctx["psi"], [8 / 15, 3 / 15])


def test_only_observed_replicate_pairs_with_named_labels(brain):
    table = al.get.isoform_usage(brain, "Clta", groupby="region", replicate="sample", top_n=2)
    assert table["transcript_id"].unique().tolist() == ["tx.2", "novel"]
    tx = table[table["transcript_id"] == "tx.2"].set_index(["region", "sample"]).sort_index()
    assert tx.index.tolist() == [("Ctx", "a"), ("Ctx", "b"), ("Hip", "b"), ("Zero", "a")]
    assert tx["gene_count"].tolist() == [12, 1, 1, 0]
    np.testing.assert_allclose(tx["psi"], [3 / 12, 0, 1, np.nan])


@pytest.mark.parametrize("options", [{"replicate": "sample"}, {"groups": ["Ctx"]}])
def test_group_options_require_groupby(brain, options):
    with pytest.raises(ValueError, match="groupby"):
        al.get.isoform_usage(brain, "Clta", **options)


def test_counts_layer_must_be_named(brain):
    brain.X = np.ones(brain.shape)
    with pytest.raises(ValueError, match="counts"):
        al.get.isoform_usage(brain, "Clta", layer=None)
    del brain.layers["counts"]
    with pytest.raises(ValueError, match="counts"):
        al.get.isoform_usage(brain, "Clta")


def test_group_names_cannot_overwrite_table_columns(brain):
    brain.obs["psi"] = brain.obs["region"]
    with pytest.raises(ValueError, match="psi"):
        al.get.isoform_usage(brain, "Clta", "psi")
    with pytest.raises(ValueError, match="distinct"):
        al.get.isoform_usage(brain, "Clta", "region", replicate="region")


@pytest.mark.filterwarnings("error:Some .* transcripts are absent")
def test_usage_and_switch_search_share_the_selected_panel():
    cells = al.datasets.mouse_e18("umap")
    cells.obs["group"] = np.where(
        cells.obs["sample"].eq("s190"), np.where(np.arange(cells.n_obs) % 2, "A", "B"), "C"
    )
    options = dict(groupby="group", groups=["A", "B"])
    for data in (cells, al.get.pseudobulk(cells, "group")):
        detail = al.tl.switch_search(data, method="pooled", level="transcript", **options)
        for gene, n in [("Pkm", 2), ("Myl6", 7)]:
            usage = al.get.isoform_usage(data, gene, **options)
            tx = detail[detail.gene_symbol.eq(gene)].set_index("transcript_id")
            assert len(tx) == n
            observed = usage.pivot(index="transcript_id", columns="group", values="psi")
            assert set(observed.index) == set(tx.index)
            np.testing.assert_allclose(observed.loc[tx.index], tx[["psi_1", "psi_2"]])


def test_no_measured_gene_and_mixed_panels_are_distinct(brain):
    with pytest.warns(UserWarning, match="panels differ"):
        joined = al.concat({"missing": brain[:, :3], "full": brain}, label="library")
    with pytest.raises(ValueError, match="No measured transcripts"):
        al.get.isoform_usage(joined, "Pkm", "library", groups=["missing"])
    pooled = al.get.pseudobulk(joined, "region")
    with pytest.warns(UserWarning, match="Padded zeros"):
        al.get.isoform_usage(pooled, "Pkm", "region")
