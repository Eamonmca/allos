"""Integration checks using only the installed mouse fixtures and a scratch folder."""

import gzip
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pyBigWig
import pysam
import pytest

from allos.atlas_plots import plot_isoform_coordinates
from allos.bam_tracks import bam_to_bigwig, split_bam_by_celltype
from allos.datasets import mouse_bam, mouse_gtf, mouse_spatial
from allos.readers_tests import download_test_data
from allos.transcript_data import TranscriptData


def test_mouse_bam_routing_and_depth(tmp_path):
    bam, cells = mouse_bam()
    assert len(cells) == 47 and cells.index.is_unique
    assert cells.cell_type.nunique() == 8
    with pysam.AlignmentFile(bam, "rb") as source:
        assert source.has_index() and source.references == ("10",)
        reads = list(source.fetch("10"))
    assert len(reads) == 62
    start = min(r.reference_start for r in reads)
    end = max(r.reference_end for r in reads)
    expected = np.zeros(end - start)
    for read in reads:
        assert read.query_sequence is None and read.get_tag("CB") in cells.index
        assert read.get_tag("CB") == read.get_tag("BC") and "N" in read.cigarstring
        for left, right in read.get_blocks():
            expected[left - start : right - start] += 1

    def depth(path):
        with pyBigWig.open(str(path)) as track:
            return np.nan_to_num(track.values("10", start, end))

    out = tmp_path / "tracks"
    rows = split_bam_by_celltype(bam, cells, out, bigwig=True, threads=1)
    assert len(rows) == 8 and rows.reads.sum() == rows.coverage_reads.sum() == len(reads)
    assert rows.missing_tag.sum() == rows.unmatched.sum() == 0
    observed = np.zeros_like(expected)
    for row in rows.itertuples():
        with pysam.AlignmentFile(out / row.bam, "rb") as f:
            assert f.has_index() and f.mapped == row.reads
            assert all(cells.at[r.get_tag("CB"), "cell_type"] == row.cell_type for r in f.fetch())
        observed += depth(out / row.bigwig)
    np.testing.assert_array_equal(observed, expected)
    np.testing.assert_array_equal(depth(bam_to_bigwig(bam, tmp_path / "pooled.bw")), expected)


def test_mouse_spatial_counts_and_models():
    adata = mouse_spatial()
    assert adata.shape == (120, 19) and adata.X.sum() == 1847
    assert adata.obs_names.is_unique and adata.var_names.is_unique
    assert adata.obsm["spatial"].shape == (120, 2)
    assert np.isfinite(adata.obsm["spatial"]).all()
    assert set(adata.var.geneId) == {"Snap25", "Clta", "Bin1", "Mbp"}
    td = TranscriptData(str(mouse_gtf()))
    for gene in adata.var.geneId.unique():
        assert set(td.get_transcripts_by_gene_name(gene)) == set(adata.var_names[adata.var.geneId == gene])
    ids = list(adata.var_names[adata.var.geneId == "Snap25"])
    fig, selected, *_ = plot_isoform_coordinates(
        adata, td, "Snap25", ids, basis="spatial", flip_y=True, layout="strips"
    )
    try:
        assert list(selected) == ids
        fig.canvas.draw()
    finally:
        plt.close(fig)


def test_mouse_download_cache(tmp_path, monkeypatch):
    folder = tmp_path / "cache"
    monkeypatch.setenv("ALLOS_CACHE_DIR", str(folder))
    src = tmp_path / "mini.tsv.gz"
    src.write_bytes(gzip.compress(b"gene\tcount\nMyl6\t3\n"))
    result = Path(download_test_data(src.as_uri()))
    assert result == folder / "mini.tsv" and result.read_bytes() == gzip.decompress(src.read_bytes())
    assert Path(download_test_data(src.as_uri(), decompress=False)).read_bytes() == src.read_bytes()
    src.unlink()
    assert Path(download_test_data(src.as_uri())) == result
    with pytest.raises(ValueError):
        download_test_data(src.as_uri(), output_filename="../outside.tsv")
    src.write_bytes(b"broken")
    with pytest.raises(gzip.BadGzipFile):
        download_test_data(src.as_uri(), output_filename="bad.tsv.gz")
    assert not list(folder.glob("bad*"))


def test_mouse_bam_coverage_keeps_trackplot_independent(tmp_path):
    import anndata as ad
    from trackplot.plot import Plot

    original = Plot.plot
    from allos.coverage_plots import plot_gene_coverage

    assert Plot.plot is original
    bam, cells = mouse_bam()
    # Trackplot expects a sorted, indexed annotation. Keep any generated files in the sandbox.
    gtf = tmp_path / "mouse.gtf"
    records = mouse_gtf().read_text().splitlines(keepends=True)
    records.sort(key=lambda row: (row.split("\t")[0], int(row.split("\t")[3])))
    gtf.write_text("".join(records))
    annotation = pysam.tabix_index(str(gtf), preset="gff", keep_original=True)
    fig = plot_gene_coverage(
        ad.AnnData(obs=cells.copy()),
        TranscriptData(str(mouse_gtf())),
        "Myl6",
        bc_col="barcode",
        bam_column="sample",
        bam_paths={"s190": str(bam)},
        gtf_file=annotation,
        visible_groups=["radial glia", "mature GABAergic"],
    )
    try:
        fig.canvas.draw()
        assert len(fig.axes) >= 2
        for axis in fig.axes[:2]:
            assert any(
                np.max(path.vertices[:, 1]) > 0 for obj in axis.collections for path in obj.get_paths()
            )
        assert Plot.plot is original
    finally:
        plt.close(fig)
