"""Grouped count matrices must preserve the evidence in their source observations."""

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

import allos as al


@pytest.fixture
def cells():
    obs = pd.DataFrame(
        {
            "region": ["Ctx", "Ctx", "Hip", "Ctx", "Hip", None],
            "donor": ["a", "a", "b", "b", "b", None],
            "batch": [1, 1, 2, 2, 2, 3],
            "barcode": list("abcdef"),
        },
        index=list("abcdef"),
    )
    var = pd.DataFrame({"gene_symbol": ["Clta", "Clta", "Pkm"]}, index=["t1.2", "t2", "t3"])
    counts = [[200, 8, 1], [110, 12, 0], [8, 145, 0], [0, 0, 0], [2, 115, 3], [99, 99, 99]]
    data = al.io.from_counts(np.asarray(counts, dtype=np.uint8), obs=obs, var=var)
    data.X = np.full(data.shape, 0.1)
    data.obsm["X_umap"] = np.ones((data.n_obs, 2))
    return data


@pytest.mark.parametrize("matrix", [np.asarray, sparse.csr_matrix, sparse.csc_matrix])
def test_observed_pairs_and_independent_counts(cells, matrix):
    counts = cells.layers.pop("counts").toarray()
    cells.layers["umi"] = matrix(counts)
    bulk = al.get.pseudobulk(cells, "region", replicate="donor", layer="umi", covariates=["batch"])
    assert isinstance(bulk, ad.AnnData) and bulk.obs_names.is_unique
    assert set(bulk.obs) == {"region", "donor", "batch", "psbulk_cells", "psbulk_counts"}
    assert "X_umap" not in bulk.obsm
    pd.testing.assert_frame_equal(bulk.var, cells.var)
    for x in (bulk.X, bulk.layers["counts"]):
        assert sparse.isspmatrix_csr(x) and x.dtype == np.int64
    table = bulk.obs.join(bulk.to_df()).set_index(["region", "donor"]).sort_index()
    assert table.index.tolist() == [("Ctx", "a"), ("Ctx", "b"), ("Hip", "b")]
    assert table.batch.tolist() == [1, 2, 2]
    assert table.psbulk_cells.tolist() == [2, 1, 2]
    assert table.psbulk_counts.tolist() == [331, 0, 273]
    np.testing.assert_array_equal(table[bulk.var_names], [[310, 20, 1], [0, 0, 0], [10, 260, 3]])
    bulk.X.data.fill(0)
    assert bulk.layers["counts"].sum() == 604
    np.testing.assert_array_equal(cells.X, 0.1)
    assert cells.layers["umi"].sum() == 901


def test_replicate_usage_and_pooled_screen(cells):
    bulk = al.get.pseudobulk(cells, "region", replicate="donor")

    def usage(data):
        table = al.get.isoform_usage(data, "Clta", "region", replicate="donor")
        return table.set_index(["region", "donor", "transcript_id"]).sort_index()

    def screen(data):
        return al.tl.switch_search(data, "region", method="pooled", level="transcript")

    pd.testing.assert_frame_equal(usage(cells), usage(bulk))
    assert len(screen(cells)) == 2
    pd.testing.assert_frame_equal(screen(cells), screen(bulk))


@pytest.mark.parametrize("feature", ["gene", "exon", "junction"])
def test_aggregate_before_or_after_projection(feature, tmp_path):
    spots = al.datasets.mouse_spatial()
    al.pp.annotate_transcripts(spots, al.datasets.mouse_gtf())
    bulk = al.get.pseudobulk(spots, "region", groups=["DG", "CA3"])
    assert bulk.obs.region.tolist() == ["DG", "CA3"]
    assert "spatial" not in bulk.obsm
    path = tmp_path / "bulk.h5ad"
    bulk.write_h5ad(path)
    saved = ad.read_h5ad(path)
    assert al.get.transcripts(saved).transcript_ids.equals(spots.var_names)

    def project(adata):
        if feature == "gene":
            return al.get.gene_counts(adata)
        return al.get.project_counts(adata, feature, gene="Clta")

    first = project(saved)
    second = al.get.pseudobulk(project(spots), "region", groups=["DG", "CA3"])
    for result in (first, second):
        assert result.uns["allos"]["feature_type"] == feature
        assert result.obs.psbulk_cells.tolist() == [3, 2]
        np.testing.assert_array_equal(result.obs.psbulk_counts, result.X.sum(axis=1).A1)
    assert al.get.pseudobulk(first, "region").obs.psbulk_cells.sum() == 5
    assert first.var_names.equals(second.var_names)
    assert (first.layers["counts"] != second.layers["counts"]).nnz == 0
    if feature != "gene":
        assert second.uns["allos"]["unit"] == "assignment"
        assert (
            first.varm["transcript_membership"] != second.varm["transcript_membership"]
        ).nnz == 0


@pytest.mark.parametrize("sparse_frame", [False, True])
def test_unassigned_counts_stay_separate_by_gene(cells, tmp_path, sparse_frame):
    values = [[3, 4], [1, 8], [5, 0], [1, 6], [2, 0], [4, 4]]
    extra = pd.DataFrame(values, index=cells.obs_names, columns=["Pkm", "Clta"])
    cells.obsm["unassigned"] = extra.astype(pd.SparseDtype("int64", 0)) if sparse_frame else extra
    path = tmp_path / "unassigned.h5ad"
    al.get.pseudobulk(cells, "region").write_h5ad(path)
    bulk = ad.read_h5ad(path)
    assert bulk.obs.psbulk_counts.tolist() == [331, 273]
    genes = al.get.gene_counts(bulk, include_unassigned=True)
    np.testing.assert_array_equal(genes.to_df()[["Clta", "Pkm"]], [[348, 6], [270, 10]])


def test_partial_panels_remain_incomplete(cells, tmp_path):
    # Ctx pools two panels, only one of which measured t2.
    with pytest.warns(UserWarning, match="panels differ"):
        data = al.concat({"one": cells[:1, [0, 2]].copy(), "two": cells[1:].copy()})
    path = tmp_path / "panels.h5ad"
    al.get.pseudobulk(data, "region").write_h5ad(path)
    bulk = ad.read_h5ad(path)
    source = bulk.obs.set_index("region")[bulk.uns["allos"]["concat_label"]]
    measured = bulk.varm["allos_measured"]
    assert measured.loc["t1.2"].all()
    assert not measured.at["t2", source["Ctx"]] and measured.at["t2", source["Hip"]]
    with pytest.warns(UserWarning, match="unmeasured"):
        assert al.tl.switch_search(bulk, "region", method="pooled").empty


def test_validate_inputs_only_in_selected_groups(cells):
    cells.obs.at["a", "donor"] = None
    with pytest.raises(ValueError, match="replicate"):
        al.get.pseudobulk(cells, "region", replicate="donor")
    with pytest.raises(ValueError, match="constant"):
        al.get.pseudobulk(cells, "region", covariates=["batch"])
    hip = al.get.pseudobulk(cells, "region", groups=["Hip"], replicate="donor")
    assert hip.obs.psbulk_cells.tolist() == [2]
    with pytest.raises(ValueError, match="counts"):
        al.get.pseudobulk(cells, "region", layer="missing")


def test_no_cell_distributions_from_pooled_counts(cells):
    bulk = al.get.pseudobulk(cells, "region", replicate="donor")
    with pytest.raises(ValueError, match="individual cells"):
        al.pl.isoform_dotplot(bulk, "Clta", "region")
    with pytest.raises(ValueError, match="individual cells"):
        al.pl.isoform_violin(bulk, "Clta", "region")
    with pytest.raises(ValueError, match="individual cells"):
        al.pl.isoform_heatmap(bulk, "Clta", "region", add_gex_band=True)


def test_saving_does_not_reverse_contrast_or_misalign_colours(cells, tmp_path):
    cells.obs["region"] = pd.Categorical(cells.obs.region, categories=["Ctx", "Hip"])
    cells.uns["region_colors"] = ["red", "blue"]
    # Repeated strings would otherwise be sorted by H5AD on save.
    cells.obs["label"] = cells.obs.region.astype(object)
    path = tmp_path / "order.h5ad"
    for key in ["label", "region"]:
        bulk = al.get.pseudobulk(cells, key, groups=["Hip", "Ctx"], replicate="donor")
        bulk.write_h5ad(path)
        saved = ad.read_h5ad(path)
        if key == "region":
            assert list(saved.uns["region_colors"]) == ["blue", "red"]
        result = al.tl.switch_search(saved, key, method="pooled", level="transcript")
        assert result.group_1.eq("Hip").all() and result.group_2.eq("Ctx").all()
        assert result.set_index("transcript_id").at["t1.2", "delta_psi"] < 0


def test_pooling_drops_cell_qc_and_preserves_feature_annotations(cells):
    cells.var["allos_custom"] = ["a", "b", "c"]
    al.pp.calculate_qc_metrics(cells, inplace=True)
    bulk = al.get.pseudobulk(cells, "region", groups=["Hip"])
    assert bulk.var.columns.tolist() == ["gene_symbol", "allos_custom"]
    assert "allos_total_counts" in cells.var
    assert bulk.obs.psbulk_counts.tolist() == [273]


@pytest.mark.filterwarnings("error:Constructing a Categorical")
def test_selected_ordered_groups_reuse_pooling_codes(cells):
    cells.obs["region"] = pd.Categorical(
        cells.obs.region, categories=["Hip", "Other", "Ctx"], ordered=True
    )
    bulk = al.get.pseudobulk(cells, "region", groups=["Ctx"], replicate="donor")
    assert bulk.obs.region.cat.ordered
    assert bulk.obs.region.cat.categories.tolist() == ["Ctx"]
    assert bulk.obs.region.tolist() == ["Ctx", "Ctx"]
    assert bulk.obs.psbulk_cells.tolist() == [2, 1]
