"""Verify cell-level read counts against alignments and pooled coverage tracks."""

from collections import defaultdict

import anndata as ad
import numpy as np
import pandas as pd
import pysam
import pytest
from scipy import sparse

import allos as al
from allos._bam import read_tracks


@pytest.fixture
def mouse():
    bam, cells = al.datasets.mouse_bam()
    return bam, cells, al.io.read_gtf(al.datasets.mouse_gtf())


def test_every_cell_and_unannotated_intron(mouse, tmp_path):
    bam, cells, td = mouse
    cells.loc["empty"] = ["empty", "no reads", "s190"]
    cells = cells.iloc[::-1]
    data = al.io.read_bam_junctions(bam, cells, "Myl6", transcript_data=td)
    pd.testing.assert_frame_equal(data.obs, cells)
    assert data.var_names.is_unique and data.shape == (48, 8)
    assert data.var["gene_symbol"].eq("Myl6").all()
    assert data.var["chrom"].eq("10").all() and data.var["strand"].eq("-").all()
    pairs = list(zip(data.var["start"], data.var["end"], strict=True))
    assert [pair for pair, flag in zip(pairs, data.var["annotated"], strict=True) if not flag] == [
        (128492709, 128493538)
    ]

    with pysam.AlignmentFile(bam) as source:
        by_cell = defaultdict(list)
        for read in source.fetch("10"):
            by_cell[read.get_tag("CB")].append(read)
        assert set(pairs) == set(source.find_introns(source.fetch("10")))
        expected = [source.find_introns(iter(by_cell[cell])) for cell in cells.index]

    counts = data.layers["counts"]
    assert sparse.isspmatrix_csr(counts) and counts.dtype.kind in "iu"
    np.testing.assert_array_equal(counts.toarray(), [[hits[p] for p in pairs] for hits in expected])
    assert (data.X != counts).nnz == 0
    data.X.data.fill(0)
    data.write_h5ad(tmp_path / "junctions.h5ad")
    saved = ad.read_h5ad(tmp_path / "junctions.h5ad")
    assert saved.layers["counts"].sum() > 0
    meta = saved.uns["allos"]
    assert (meta["feature_type"], meta["source"], meta["unit"]) == ("junction", "bam", "read")


def test_attached_models_and_barcode_column_match_coverage(mouse):
    bam, cells, td = mouse
    ids = td.get_transcripts_by_gene_name("Myl6")
    obs = cells.iloc[::2].rename(index=lambda key: f"s190-{key}")
    data = ad.AnnData(obs=obs, var=pd.DataFrame({"gene_symbol": "Myl6"}, index=ids))
    data.obsm["X_umap"] = np.arange(2 * len(obs)).reshape(-1, 2)
    al.pp.annotate_transcripts(data, td)
    opts = dict(barcode_key="barcode", barcode_tag="BC", min_mapq=30)
    result = al.io.read_bam_junctions(bam, data, td.get_transcript_info(ids[0])["gene_id"], **opts)
    pd.testing.assert_frame_equal(result.obs, obs)
    np.testing.assert_array_equal(result.obsm["X_umap"], data.obsm["X_umap"])
    tracks = read_tracks(data, bam, "10", 128490859, 128493875, groupby="cell_type", **opts)
    pairs = list(zip(result.var["start"], result.var["end"], strict=True))
    for label, track in tracks.items():
        totals = result.layers["counts"][obs["cell_type"].eq(label).to_numpy()].sum(axis=0)
        np.testing.assert_array_equal(
            np.asarray(totals).ravel(), [track.junctions[p] for p in pairs]
        )
        assert totals.sum() == sum(track.junctions.values())


def test_no_matching_barcodes_is_not_an_empty_locus(mouse):
    bam, cells, td = mouse
    with pytest.raises(ValueError, match="No matching barcodes"):
        al.io.read_bam_junctions(
            bam, cells.add_prefix("other-", axis=0), "Myl6", transcript_data=td
        )
    empty = al.io.read_bam_junctions(bam, cells, "Myl6", transcript_data=td, min_mapq=61)
    assert empty.shape == (len(cells), 0)


def test_measured_models_and_stable_ids(mouse, tmp_path):
    bam, cells, td = mouse
    rows = td.get_transcripts_by_gene_name("Myl6")
    first = rows[0]
    stable = td.get_transcript_info(first)["gene_id"]
    # A second locus called Myl6 forces stable IDs, even when querying only the first.
    path = tmp_path / "models.gtf"
    path.write_text(
        al.datasets.mouse_gtf().read_text()
        + '2\t.\texon\t1\t10\t.\t+\t.\ttranscript_id "x"; gene_name "Myl6"; gene_id "other";\n'
    )
    td = al.io.read_gtf(path)
    data = al.io.from_counts(
        pd.DataFrame(1, index=cells.index, columns=[first, "x"]), gene_symbols=td.gene_symbols
    )
    al.pp.annotate_transcripts(data, td)
    with pytest.raises(ValueError, match="Multiple gene IDs"):
        al.io.read_bam_junctions(bam, data, "Myl6")
    projected = al.get.project_counts(data, "junction", gene=stable)
    for ref in (None, td):
        result = al.io.read_bam_junctions(bam, data, stable, transcript_data=ref)
        assert set(result.var_names[result.var["annotated"]]) == set(projected.var_names)
        assert result.var_names.str.startswith(stable + ":").all()
