"""Small real BAMs and independent, base-resolved coverage expectations."""

from pathlib import Path
import shutil
import subprocess

import anndata as ad
import numpy as np
import pandas as pd
import pyBigWig
import pysam
import pytest

from allos.bam_tracks import bam_to_bigwig, split_bam_by_celltype


def make_bam(path, rows, *, sort="coordinate", tag="CB", length=100):
    header = {"HD": {"VN": "1.6", "SO": sort}, "SQ": [{"SN": "a", "LN": length}, {"SN": "b", "LN": 50}]}
    with pysam.AlignmentFile(path, "wb", header=header) as out:
        for i, (bc, tid, pos, cigar, flag, q) in enumerate(rows):
            r = pysam.AlignedSegment(out.header)
            r.query_name = f"r{i}"
            r.flag = flag
            r.reference_id = tid
            r.reference_start = pos
            r.mapping_quality = q
            if cigar:
                r.cigarstring = cigar
                r.query_sequence = "A" * r.infer_query_length()
            if bc is not None:
                r.set_tag(tag, bc)
            r.set_tag("UB", "TATA")
            out.write(r)
    return path


def values(path, chrom="a"):
    with pyBigWig.open(str(path)) as bw:
        return np.array(bw.values(chrom, 0, bw.chroms(chrom)))


@pytest.fixture
def sample(tmp_path):
    return make_bam(
        tmp_path / "input.bam",
        [
            ("A-1", 0, 0, "2S3M2I2=3N1X2D3M", 0, 60),
            ("B", 0, 2, "5M", 16, 50),
            ("A-1", 0, 3, "3M", 0, 45),
            ("A-1", 0, 4, "5M", 0, 5),
            ("C", 0, 5, "2M", 0, 30),
            (None, 0, 6, "4M", 0, 60),
            *[("B", 0, 10, "3M", flag, 60) for flag in (256, 512, 1024, 2048)],
            ("B", 1, 48, "2M", 16, 60),
            ("A-1", -1, -1, None, 4, 0),
        ],
    )


def test_combined_and_standalone_depth(tmp_path, sample, monkeypatch):
    x = ad.AnnData(
        obs=pd.DataFrame(
            {"cell_type": ["Glial", "Neuron", "Empty"], "batch": ["ref"] * 3}, index=["A", "B-1", "D"]
        )
    )
    folder = tmp_path / "split"

    def forbidden(*args, **kwargs):
        pytest.fail("Sorted inputs must not be re-sorted")

    monkeypatch.setattr(pysam, "sort", forbidden)
    table = split_bam_by_celltype(
        sample, x, folder, strip_suffix=True, bigwig=True, min_mapq=10, filename_cols=["batch"]
    )
    pd.testing.assert_frame_equal(pd.read_csv(folder / "manifest.tsv", sep="\t"), table)
    assert table.bam.tolist() == [
        "input__ref__Glial__N1.bam",
        "input__ref__Neuron__N1.bam",
        "input__ref__Empty__N1.bam",
    ]
    assert table.reads.tolist() == [4, 6, 0]
    assert table.coverage_reads.tolist() == [2, 2, 0]
    assert table.sample_reads.tolist() == [12] * 3
    assert (table.missing_tag == 1).all() and (table.unmatched == 1).all()
    for row in table.itertuples():
        with pysam.AlignmentFile(folder / row.bam, "rb") as bam:
            assert bam.has_index() and bam.header["HD"]["SO"] == "coordinate"
            reads = list(bam)
            assert len(reads) == row.reads
            assert all(r.get_tag("UB") == "TATA" for r in reads)
            assert all(r.get_tag("CB") == {"Glial": "A-1", "Neuron": "B"}[row.cell_type] for r in reads)
        other = bam_to_bigwig(folder / row.bam, tmp_path / row.bigwig, min_mapq=10)
        for chrom in ("a", "b"):
            np.testing.assert_array_equal(values(other, chrom), values(folder / row.bigwig, chrom))
    a = np.zeros(100)
    a[:5] = 1
    a[3:6] += 1
    a[8] = 1
    a[11:14] = 1
    np.testing.assert_array_equal(values(folder / table.bigwig[0]), a)
    b = np.zeros(100)
    b[2:7] = 1
    np.testing.assert_array_equal(values(folder / table.bigwig[1]), b)
    np.testing.assert_array_equal(values(folder / table.bigwig[1], "b"), np.r_[np.zeros(48), 1, 1])
    assert not values(folder / table.bigwig[2]).any()
    assert not (tmp_path / "input.bam.bai").exists()


def test_per_cell_and_bigwig_only_no_intermediate_bam(tmp_path, sample, monkeypatch):
    obs = pd.DataFrame({"code": ["A-1", "not-in-bam", "B"], "cell_type": ["E", "E", "M"]})

    def forbidden(*args, **kwargs):
        pytest.fail("Direct native BigWigs need no BAM indexes")

    monkeypatch.setattr(pysam, "index", forbidden)
    out = tmp_path / "tracks"
    df = split_bam_by_celltype(
        sample,
        obs,
        out,
        barcode_col="code",
        groups="E",
        bigwig=True,
        write_bam=False,
        normalization="per_1000_cells",
    )
    assert len(df) == 1 and df.n_cells[0] == 2 and df.bam.isna().all()
    assert not list(out.glob("*.bam*"))
    np.testing.assert_equal(values(out / df.bigwig[0])[3:6], [1000, 1500, 1000])
    all_reads = bam_to_bigwig(sample, tmp_path / "all.bw", exclude_flags=0)
    assert values(all_reads)[10] == 4
    with pytest.raises(FileExistsError):
        bam_to_bigwig(sample, all_reads)


def test_repeated_barcodes_are_sample_local(tmp_path):
    bams = {s: make_bam(tmp_path / f"{s}.bam", [("A", 0, 1, "10M", 0, 60)], tag="BC") for s in ("X", "Y")}
    obs = pd.DataFrame({"barcode": ["A", "A"], "cell_type": ["one", "two"], "sample": ["X", "Y"]})
    out = tmp_path / "split"
    df = split_bam_by_celltype(bams, obs, out, barcode_col="barcode", barcode_tag="BC")
    assert list(zip(df["sample"], df.cell_type, df.reads)) == [("X", "one", 1), ("Y", "two", 1)]
    assert df.bigwig.isna().all() and not list(out.glob("*.bw"))
    with pytest.raises(ValueError, match="Select one sample"):
        split_bam_by_celltype(bams["X"], obs, tmp_path / "bad", barcode_col="barcode")
    with pytest.raises(ValueError, match="same BAM"):
        split_bam_by_celltype(dict.fromkeys(bams, bams["X"]), obs, tmp_path / "dup")
    chosen = split_bam_by_celltype(
        bams["X"], obs, tmp_path / "one", sample="X", barcode_col="barcode", barcode_tag="BC"
    )
    assert chosen.cell_type.tolist() == ["one"]


def test_bad_order_has_no_partial_results_and_can_be_repaired(tmp_path):
    obs = pd.DataFrame({"cell_type": ["x"]}, index=["A"])
    rows = [("A", 0, i, "3M", 0, 30) for i in [30, 1]]
    bam = make_bam(tmp_path / "wrong.bam", rows)
    dest = tmp_path / "out"
    with pytest.raises(ValueError, match="sort=True"):
        split_bam_by_celltype(bam, obs, dest, bigwig=True)
    assert not dest.exists()
    with pytest.raises(ValueError, match="sort=True"):
        bam_to_bigwig(bam, tmp_path / "wrong.bw")
    assert not (tmp_path / "wrong.bw").exists()
    for i, how in enumerate([True, None]):
        if how is None:
            bam = make_bam(tmp_path / "unsorted.bam", rows, sort="unsorted")
        folder = tmp_path / f"repair{i}"
        folder.mkdir()
        table = split_bam_by_celltype(bam, obs, folder, bigwig=True, sort=how)
        with pysam.AlignmentFile(folder / table.bam[0], "rb") as f:
            assert [r.reference_start for r in f.fetch("a")] == [1, 30]
        assert values(folder / table.bigwig[0]).sum() == 6
        with pytest.raises(FileExistsError):
            split_bam_by_celltype(bam, obs, folder)
    assert not list(tmp_path.glob("*.bai"))


def test_streaming_flush_preserves_spliced_tail(tmp_path):
    rows = [("A", 0, 0, "3M46000N4M", 0, 60)]
    rows.extend(("A", 0, i, "1M", 0, 60) for i in range(0, 49000, 2))
    source = make_bam(tmp_path / "runs.bam", rows, length=50000)
    expected = np.zeros(50000)
    expected[:3] += 1
    expected[46003:46007] += 1
    expected[:49000:2] += 1
    np.testing.assert_array_equal(values(bam_to_bigwig(source, tmp_path / "runs.bw")), expected)


def test_large_reference_uses_csi(tmp_path):
    source = make_bam(tmp_path / "large.bam", [("A", 0, 550000000, "10M", 0, 60)], length=600000000)
    obs = pd.DataFrame({"cell_type": ["x"]}, index=["A"])
    folder = tmp_path / "csi"
    df = split_bam_by_celltype(source, obs, folder)
    assert df["index"][0].endswith(".csi")
    with pysam.AlignmentFile(folder / df.bam[0], "rb") as f:
        assert len(list(f.fetch("a", 550000000, 550000001))) == 1


@pytest.mark.parametrize(
    "kwargs,message",
    [
        ({"barcode_tag": "XX"}, "No matching"),
        ({"groups": ["zzz"]}, "No selected"),
        ({"barcode_tag": "bad"}, "two-character"),
        ({"min_mapq": -1, "bigwig": True}, "min_mapq"),
        ({"group_col": "absent"}, "Missing"),
        ({"bigwig": True, "normalization": "bogus"}, "Choose raw"),
        ({"threads": 0}, "threads"),
        ({"write_bam": False}, "Request BAMs"),
        ({"min_mapq": 1}, "bigwig=True"),
        ({"bigwig": True, "bin_size": 10}, "base-resolved"),
    ],
)
def test_invalid_inputs(tmp_path, sample, kwargs, message):
    obs = pd.DataFrame({"cell_type": ["x"]}, index=["B"])
    with pytest.raises(ValueError, match=message):
        split_bam_by_celltype(sample, obs, tmp_path / "bad", **kwargs)
    assert not (tmp_path / "bad").exists()


def test_ambiguous_names_and_barcodes(tmp_path, sample):
    out = tmp_path / "out"
    with pytest.raises(ValueError, match="Duplicate barcode"):
        split_bam_by_celltype(
            sample, pd.DataFrame({"cell_type": ["x", "y"]}, index=["A-1", "A-2"]), out, strip_suffix=True
        )
    with pytest.raises(ValueError, match="collision"):
        split_bam_by_celltype(sample, pd.DataFrame({"cell_type": ["x y", "x/y"]}, index=["A-1", "B"]), out)
    with pytest.raises(ValueError, match="one nonmissing"):
        split_bam_by_celltype(
            sample,
            pd.DataFrame({"cell_type": ["x", "y"], "meta": ["a", "b"]}, index=["A", "B"]),
            out,
            filename_cols=["meta"],
        )
    assert not out.exists()


def test_deeptools_is_optional_and_failure_is_atomic(tmp_path, sample, monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda cmd: None)
    with pytest.raises(ImportError, match="bamCoverage"):
        bam_to_bigwig(sample, tmp_path / "out.bw", normalization="RPKM")
    monkeypatch.setattr(shutil, "which", lambda cmd: "bamCoverage")

    def fail(args, **kwargs):
        assert args[0] == "bamCoverage" and args[5:] == [
            "--normalizeUsing",
            "RPKM",
            "--binSize",
            "10",
            "-p",
            "4",
            "--ignoreDuplicates",
            "--minMappingQuality",
            "10",
        ]
        assert Path(args[2] + ".bai").exists()
        return subprocess.CompletedProcess(args, 1, stderr="external failure")

    monkeypatch.setattr(subprocess, "run", fail)
    with pytest.raises(RuntimeError, match="external failure"):
        bam_to_bigwig(sample, tmp_path / "out.bw", normalization="RPKM")
    assert not (tmp_path / "out.bw").exists() and not Path(str(sample) + ".bai").exists()
