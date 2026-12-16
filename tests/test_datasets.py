"""Public dataset loaders must work offline from the installed distribution."""

import re
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pysam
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
