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
    totals = adata.to_df().sum().groupby(adata.var["geneId"], observed=True).sum()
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
    assert adata.var_names.tolist() == adata.var["transcriptId"].tolist()
    assert set(models.values()) == {"Bin1", "Clta", "Mbp", "Myl6", "Pkm", "Snap25"}
    assert {tid: models[tid] for tid in adata.var_names} == adata.var["geneId"].to_dict()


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
