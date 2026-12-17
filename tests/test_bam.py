import anndata as ad
import numpy as np
import pandas as pd
import pysam
import pytest

from allos import datasets
from allos._bam import read_tracks

MYL6 = ("10", 128490800, 128493930)


def test_mouse_depth_and_junctions_match_pysam():
    bam, obs = datasets.mouse_bam()
    track = read_tracks(obs, bam, *MYL6)["All cells"]
    _, start, end = MYL6
    expected = np.zeros(end - start)
    with pysam.AlignmentFile(bam) as source:
        for record in source.fetch(*MYL6):
            for left, right in record.get_blocks():
                expected[max(0, left - start) : right - start] += 1
        assert track.junctions == source.find_introns(source.fetch(*MYL6))
    np.testing.assert_array_equal(track.coverage, expected)
    assert track.n_reads == len(track.reads) == 62
    assert track.junctions[128491033, 128492058] == 38


def test_group_order_sampling_and_empty_group():
    bam, obs = datasets.mouse_bam()
    obs.loc["unsequenced"] = ["absent", "empty", None]
    obs["cell_type"] = obs.cell_type.astype("category")
    ordered = read_tracks(obs, bam, *MYL6, groupby="cell_type")
    assert list(ordered) == list(obs.cell_type.cat.categories)
    adata = ad.AnnData(obs=obs.reset_index(drop=True).rename(index=str))
    original = adata.obs.copy()
    groups = ["radial glia", "empty", "Cajal-Retzius"]

    def fetch(limit):
        return read_tracks(
            adata,
            bam,
            *MYL6,
            groupby="cell_type",
            groups=groups,
            barcode_key="barcode",
            max_reads=limit,
            random_state=123,
        )

    full, sample, repeat, depth = fetch(None), fetch(3), fetch(3), fetch(0)
    pd.testing.assert_frame_equal(adata.obs, original)
    assert list(sample) == groups
    assert [t.n_reads for t in sample.values()] == [8, 0, 6]
    assert [len(t.reads) for t in sample.values()] == [3, 0, 3]
    assert not sample["empty"].coverage.any()
    for label, track in full.items():
        assert sample[label].reads == repeat[label].reads
        assert depth[label].reads == []
        for subset in sample, depth:
            np.testing.assert_array_equal(subset[label].coverage, track.coverage)
            assert subset[label].junctions == track.junctions
            assert subset[label].n_reads == track.n_reads
    empty = read_tracks(obs, bam, *MYL6, groupby="cell_type", groups=["empty"])
    assert empty["empty"].n_reads == 0


@pytest.fixture
def tiny_bam(tmp_path):
    path = tmp_path / "tiny.bam"
    header = {"HD": {"SO": "coordinate"}, "SQ": [{"SN": "1", "LN": 500}]}
    with pysam.AlignmentFile(path, "wb", header=header) as out:
        for flag, mapq in [(0, 35), (0, 2), (0x100, 50), (0x800, 50)]:
            record = pysam.AlignedSegment()
            record.query_name = f"read-{flag}-{mapq}"
            record.flag = flag
            record.reference_id = 0
            record.reference_start = 100
            record.mapping_quality = mapq
            record.cigarstring = "2S3M2I1=1X2D2M4N5M"
            record.set_tag("BC", "abc-1")
            out.write(record)
    pysam.index(str(path))
    return path


def test_clipping_splicing_and_primary_alignments(tiny_bam):
    obs = pd.DataFrame(index=["abc-1"])
    tracks = read_tracks(obs, tiny_bam, "1", 102, 116, barcode_tag="BC", min_mapq=35)
    track = tracks["All cells"]
    assert track.n_reads == 1
    assert track.coverage.tolist() == [1, 1, 1, 0, 0, 1, 1, 0, 0, 0, 0, 1, 1, 1]
    assert track.reads[0].blocks == ((102, 105), (107, 109), (113, 116))
    assert track.reads[0].junctions == ((109, 113),)
    assert track.junctions == {(109, 113): 1}
    clipped = read_tracks(obs, tiny_bam, "1", 110, 117, barcode_tag="BC")["All cells"]
    assert clipped.n_reads == 2 and not clipped.junctions
    intron = read_tracks(obs, tiny_bam, "1", 109, 113, barcode_tag="BC")["All cells"]
    assert not intron.n_reads and not intron.junctions and not intron.coverage.any()


def test_barcode_errors_and_exact_contig(tiny_bam):
    obs = pd.DataFrame(index=["abc"])
    with pytest.raises(ValueError, match="No matching barcodes"):
        read_tracks(obs, tiny_bam, "1", 100, 120, barcode_tag="BC")
    with pytest.raises(ValueError, match="CB"):
        read_tracks(obs, tiny_bam, "1", 100, 120)
    with pytest.raises(ValueError, match="Duplicate barcode"):
        read_tracks(pd.concat([obs, obs]), tiny_bam, "1", 100, 120)
    with pytest.raises(ValueError, match="chr1"):
        read_tracks(obs, tiny_bam, "chr1", 100, 120)
    tiny_bam.with_suffix(".bam.bai").unlink()
    with pytest.raises(ValueError, match="indexed BAM"):
        read_tracks(obs, tiny_bam, "1", 100, 120)


@pytest.mark.parametrize("kwargs", [{"max_reads": -1}, {"min_mapq": 256}, {"barcode_tag": "XYZ"}])
def test_invalid_options(kwargs):
    bam, obs = datasets.mouse_bam()
    with pytest.raises(ValueError, match=next(iter(kwargs))):
        read_tracks(obs, bam, *MYL6, **kwargs)
