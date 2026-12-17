"""Public dataset loaders must work offline from the installed distribution."""

import re
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pysam
import pytest
from scipy import sparse

import allos as al


def test_spatial_counts_and_coordinates():
    adata = al.datasets.mouse_spatial()
    assert isinstance(adata, ad.AnnData)
    assert adata.shape == (120, 19)
    assert adata.obs_names.is_unique and adata.var_names.is_unique
    assert adata.obsm["spatial"].shape == (120, 2)
    assert np.isfinite(adata.obsm["spatial"]).all()
    assert sparse.issparse(adata.X)
    assert adata.X.min() >= 0
    assert adata.X.sum() == 1847
    totals = adata.to_df().sum().groupby(adata.var["gene_symbol"], observed=True).sum()
    assert totals.to_dict() == {"Bin1": 33, "Clta": 393, "Mbp": 1072, "Snap25": 349}


def test_spatial_transcripts_match_gtf():
    gtf = al.datasets.mouse_gtf()
    assert isinstance(gtf, Path) and gtf.is_file()
    models = {}
    for line in gtf.read_text(encoding="utf-8").splitlines():
        if line.startswith("#") or not line:
            continue
        fields = line.split("\t")
        if fields[2] == "transcript":
            attrs = dict(re.findall(r'(\w+) "([^"]+)"', fields[8]))
            models[attrs["transcript_id"]] = attrs["gene_name"]

    adata = al.datasets.mouse_spatial()
    assert adata.var_names.str.fullmatch(r"ENSMUST\d+\.\d+").all()
    assert adata.var.columns.tolist() == ["gene_symbol"]
    assert set(models.values()) == {"Bin1", "Clta", "Mbp", "Myl6", "Pkm", "Snap25"}
    assert {tid: models[tid] for tid in adata.var_names} == adata.var["gene_symbol"].to_dict()


def test_indexed_bam_matches_cell_labels():
    bam, cells = al.datasets.mouse_bam()
    assert isinstance(bam, Path) and bam.is_file()
    assert isinstance(cells, pd.DataFrame)
    assert len(cells) == 47 and cells.index.is_unique
    assert cells.index.tolist() == cells["barcode"].tolist()
    assert cells["cell_type"].nunique() == 8
    assert set(cells["sample"]) == {"s190"}
    with pysam.AlignmentFile(bam, "rb") as source:
        assert source.has_index()
        reads = list(source.fetch("10"))
    assert len(reads) == 62
    assert {read.get_tag("CB") for read in reads} == set(cells.index)
    assert all("N" in read.cigarstring for read in reads)
    assert all(read.query_sequence is None and read.query_qualities is None for read in reads)


def test_loaders_isolate_mutable_data():
    adata = al.datasets.mouse_spatial()
    adata.X.data.fill(0)
    adata.obsm["spatial"][:] = 0
    fresh = al.datasets.mouse_spatial()
    assert fresh.X.sum() == 1847
    assert fresh.obsm["spatial"].any()

    _, cells = al.datasets.mouse_bam()
    del cells["sample"]
    _, fresh_cells = al.datasets.mouse_bam()
    assert "sample" in fresh_cells


def test_full_section_matches_public_counts_and_coordinates():
    adata = al.datasets.mouse_spatial(full_section=True)
    assert adata.shape == (2560, 50)
    assert adata.obs_names.is_unique and adata.var_names.is_unique
    assert adata.var["gene_symbol"].eq("Myl6").sum() == 10
    assert adata.var["gene_symbol"].eq("Clta").sum() == 5
    assert adata.var_names.str.fullmatch(r"ENSMUST\d+\.\d+").all()
    assert sparse.isspmatrix_csr(adata.X)
    assert np.issubdtype(adata.X.dtype, np.integer)
    assert adata.X.min() == 0 and adata.X.nnz == 21351
    assert (adata.X.sum(axis=1) == 0).sum() == 9
    totals = pd.Series(np.asarray(adata.X.sum(axis=0)).ravel(), index=adata.var_names)
    assert totals.groupby(adata.var["gene_symbol"], observed=True).sum().to_dict() == {
        "Bin1": 795,
        "Clta": 7900,
        "Gnas": 23096,
        "Mbp": 28528,
        "Myl6": 9719,
        "Pkm": 2812,
        "Snap25": 7829,
    }
    assert adata.X.sum() == 80679
    unassigned = adata.obsm["unassigned"]
    assert unassigned.index.equals(adata.obs_names)
    assert unassigned.shape == (2560, 7) and unassigned.to_numpy().sum() == 114850
    assert unassigned["Myl6"].sum() == 2071
    assert adata.obs_names[0] == "CCGAACCTTCCCGGCC"
    assert tuple(adata.obsm["spatial"][0]) == (9761, 10535)
    assert len(np.unique(adata.obsm["spatial"], axis=0)) == 2560
    assert "region" not in adata.obs


def test_full_section_recovers_every_spot_in_the_small_example():
    small = al.datasets.mouse_spatial()
    full = al.datasets.mouse_spatial(full_section=True)
    keys = ["array_row", "array_col"]
    spots = full.obs.reset_index().set_index(keys)["barcode"]
    assert spots.index.is_unique
    barcodes = spots.loc[pd.MultiIndex.from_frame(small.obs[keys])].to_list()
    subset = full[barcodes, small.var_names]
    np.testing.assert_array_equal(subset.obsm["spatial"], small.obsm["spatial"])
    np.testing.assert_array_equal(subset.X.toarray(), small.X.toarray())
    np.testing.assert_array_equal(subset.var["gene_symbol"], small.var["gene_symbol"])


def test_full_section_h5ad_round_trip(tmp_path):
    original = al.datasets.mouse_spatial(full_section=True)
    path = tmp_path / "cbs1.h5ad"
    original.write_h5ad(path)
    copy = ad.read_h5ad(path)
    assert copy.obs_names.equals(original.obs_names)
    assert copy.var_names.equals(original.var_names)
    assert (copy.X != original.X).nnz == 0
    assert copy.uns == original.uns
    np.testing.assert_array_equal(copy.obsm["spatial"], original.obsm["spatial"])
    pd.testing.assert_frame_equal(copy.obsm["unassigned"], original.obsm["unassigned"])


@pytest.mark.parametrize(
    ("section", "shape", "total", "undef", "first", "xy", "source"),
    [
        ("CBS1", (2560, 50), 80679, 114850, "CCGAACCTTCCCGGCC", (9761, 10535), "GSM4656183"),
        ("CBS2", (2500, 50), 128209, 101253, "TACCTGCTGCACTGTG", (4961, 6639), "GSM4656182"),
        ("MOB", (918, 42), 11466, 10379, "GCGCTGCTTTGCATTT", (21428, 11969), "GSM4656184"),
    ],
)
def test_named_sections_match_source(section, shape, total, undef, first, xy, source):
    spots = al.datasets.mouse_spatial(section=section)
    assert spots.shape == shape and spots.uns["section"] == section
    assert spots.uns["counts_accession"] == source
    assert spots.obs_names[0] == first
    assert tuple(spots.obsm["spatial"][0]) == xy
    assert len(np.unique(spots.obsm["spatial"], axis=0)) == len(spots)
    assert spots.obsm["unassigned"].to_numpy().sum() == undef
    assert spots.layers["counts"].sum() == total
    assert al.get.gene_counts(spots, include_unassigned=True).X.sum() == total + undef


def test_unknown_section():
    with pytest.raises(ValueError, match="CBS2"):
        al.datasets.mouse_spatial(section="other")


def test_visual_cortex_counts_and_annotations(tmp_path):
    cells = al.datasets.mouse_cortex()
    assert cells.shape == (1838, 23)
    assert cells.obs_names.is_unique and cells.obs_names.str.fullmatch(r"cell\d+").all()
    assert cells.obs.groupby("age", observed=True)["sample"].nunique().to_dict() == dict.fromkeys(
        ["P14", "P21", "P28", "P56"], 2
    )
    assert cells.var.gene_id.nunique() == cells.var.gene_symbol.nunique() == 6
    assert np.issubdtype(cells.X.dtype, np.integer) and cells.X.sum() == 1903
    assert (cells.X.sum(axis=1) > 0).all()
    al.pp.annotate_transcripts(cells, al.datasets.mouse_gtf())
    cells.X.data.fill(0)
    cells.write_h5ad(tmp_path / "cortex.h5ad")
    loaded = ad.read_h5ad(tmp_path / "cortex.h5ad")
    assert loaded.layers["counts"].sum() == 1903
    assert loaded.obs_names.equals(cells.obs_names)
    assert loaded.uns["counts_accession"] == "dat-jz78f87"


def test_brain_mouse_keys_preserve_paired_regions_and_cortex():
    brain = al.datasets.mouse_brain()
    assert brain.shape == (5582, 23)
    assert brain.layers["counts"].sum() == 5849
    assert brain.obs["sample"].nunique() == 22
    assert brain.obs.mouse_id.nunique() == 12
    assert not brain.obs.isna().any().any()
    assert brain.obs.groupby("mouse_id", observed=True).age.nunique().eq(1).all()
    mice = {k: set(v.mouse_id) for k, v in brain.obs.groupby("region", observed=True)}
    assert len(mice["Visual cortex"] & mice["Hippocampus"]) == 6
    assert mice["Cerebellum"] == mice["Striatum"] == {"P56_M1", "P56_M2"}
    assert mice["Cerebellum"] <= mice["Hippocampus"]
    assert mice["Thalamus"].isdisjoint(mice["Hippocampus"] | mice["Visual cortex"])
    source = al.datasets.mouse_cortex()
    cortex = brain[brain.obs.region.eq("Visual cortex")]
    assert cortex.obs_names.equals(source.obs_names)
    assert cortex.var_names.equals(source.var_names)
    assert (cortex.X != source.X).nnz == 0


@pytest.mark.parametrize(
    ("section", "n", "models", "counts", "unassigned", "regions", "published"),
    [
        ("CBS1", 2560, 1168, 940481, 627594, 13, 126),
        ("CBS2", 2500, 1158, 892659, 524398, 12, 166),
        ("MOB", 918, 1001, 214857, 87966, 5, 36),
    ],
)
def test_sit_count_totals_labels_and_publication_panel(
    section, n, models, counts, unassigned, regions, published
):
    a = al.datasets.mouse_spatial(section=section, panel="publication")
    assert a.shape == (n, models)
    assert a.obs.region.nunique() == regions and not a.obs.region.isna().any()
    assert a.layers["counts"].sum() == counts
    assert a.obsm["unassigned"].shape == (n, 253)
    assert a.obsm["unassigned"].to_numpy().sum() == unassigned
    assert a.var.loc[a.var["sit_" + section], "gene_symbol"].nunique() == published
    assert a.var.loc[a.var.sit_ISS, "gene_symbol"].nunique() == 9
    demo = al.datasets.mouse_spatial(section=section)
    shared = demo.var_names[demo.var.gene_symbol.isin(a.var.gene_symbol)]
    assert a.obs_names.equals(demo.obs_names)
    assert (a[:, shared].X != demo[:, shared].X).nnz == 0
    np.testing.assert_array_equal(a.obsm["spatial"], demo.obsm["spatial"])
    if section == "MOB":
        assert a.obsm["unassigned"]["Sept5"].sum() == 376
        assert "Sept5" not in set(a.var.gene_symbol)
        plp = a[:, a.var.gene_symbol == "Plp1"]
        for region, expected in [
            ("Granule Cell Layer (GCL+RMS)", (130, 173)),
            ("Olfactory Nerve Layer (ONL)", (51, 260)),
        ]:
            subset = plp[plp.obs.region.eq(region)]
            assert (subset[:, "ENSMUST00000033800.12"].X.sum(), subset.X.sum()) == expected


def test_sit_reference_covers_all_released_models():
    models = al.io.read_gtf(al.datasets.mouse_gtf(panel="publication"))
    seen = set()
    for section in ("CBS1", "CBS2", "MOB"):
        data = al.datasets.mouse_spatial(section=section, panel="publication")
        al.pp.annotate_transcripts(data, models)
        assert data.varm["allos_transcripts"].reference_id.eq(data.var_names).all()
        seen.update(data.var_names)
    assert len(seen) == 1230


def test_sit_selection():
    for load in [al.datasets.mouse_gtf, al.datasets.mouse_spatial]:
        with pytest.raises(ValueError, match="publication"):
            load(panel="unavailable")
    data = al.datasets.mouse_spatial(panel="publication")
    assert data.uns["section"] == "CBS1"
    assert data.obs.region.eq("Outside").sum() == 28
    assert data.var.gene_symbol.nunique() == 253
    assert data.var.loc[data.var.sit_CBS1 & data.var.sit_CBS2, "gene_symbol"].nunique() == 61
