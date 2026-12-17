"""Read back exported alignments and verify BigWig signal against hand-built depths."""

import anndata as ad
import numpy as np
import pandas as pd
import pyBigWig
import pysam
import pytest

import allos as al


def make_bam(path, rows, *, sort="coordinate", tag="CB", length=100):
    header = {"HD": {"SO": sort}, "SQ": [{"SN": "a", "LN": length}, {"SN": "b", "LN": 50}]}
    with pysam.AlignmentFile(path, "wb", header=header) as out:
        for i, (barcode, tid, pos, cigar, flag, mapq) in enumerate(rows):
            r = pysam.AlignedSegment(out.header)
            r.query_name = f"r{i}"
            r.flag = flag
            r.reference_id = tid
            r.reference_start = pos
            r.mapping_quality = mapq
            if cigar:
                r.cigarstring = cigar
                r.query_sequence = "A" * r.infer_query_length()
            if barcode is not None:
                r.set_tag(tag, barcode)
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


def test_split_preserves_records_and_filters_only_signal(tmp_path, sample, monkeypatch):
    x = ad.AnnData(
        obs=pd.DataFrame({"kind": ["Glial", "Neuron", "Empty"]}, index=["A", "B-1", "D"])
    )
    folder = tmp_path / "split"

    def forbidden(*args, **kwargs):
        pytest.fail("Sorted inputs should stream directly")

    monkeypatch.setattr(pysam, "sort", forbidden)
    table = al.io.split_bam(
        x, bam=sample, out_dir=folder, groupby="kind", strip_suffix=True, bigwig=True, min_mapq=10
    )
    pd.testing.assert_frame_equal(pd.read_table(folder / "manifest.tsv"), table, check_dtype=False)
    assert table.set_index("group").reads.to_dict() == {"Glial": 4, "Neuron": 6, "Empty": 0}
    assert table.set_index("group").coverage_reads.to_dict() == {
        "Glial": 2,
        "Neuron": 2,
        "Empty": 0,
    }
    assert (table.sample_reads == 12).all()
    assert (table.missing_tag == 1).all() and (table.unmatched == 1).all()
    for row in table.itertuples(index=False):
        assert (folder / row.index).is_file()
        with pysam.AlignmentFile(folder / row.bam, "rb") as bam:
            assert bam.has_index() and bam.header["HD"]["SO"] == "coordinate"
            reads = list(bam)
            assert len(reads) == row.reads
            assert all(r.get_tag("UB") == "TATA" for r in reads)
            assert all(r.get_tag("CB") == {"Glial": "A-1", "Neuron": "B"}[row.group] for r in reads)
    tracks = table.set_index("group").bigwig
    a = np.zeros(100)
    a[:5] = 1
    a[3:6] += 1
    a[8] = 1
    a[11:14] = 1
    np.testing.assert_array_equal(values(folder / tracks["Glial"]), a)
    b = np.zeros(100)
    b[2:7] = 1
    np.testing.assert_array_equal(values(folder / tracks["Neuron"]), b)
    np.testing.assert_array_equal(values(folder / tracks["Neuron"], "b"), np.r_[np.zeros(48), 1, 1])
    assert not values(folder / tracks["Empty"]).any()
    assert not (tmp_path / "input.bam.bai").exists()


def test_bigwig_only_scaling_counts_cells_with_zero_reads(tmp_path, sample, monkeypatch):
    obs = pd.DataFrame({"code": ["A-1", "absent", "B"], "kind": ["E", "E", "M"]})

    def forbidden(*args, **kwargs):
        pytest.fail("Direct native BigWigs need no BAM indexes")

    monkeypatch.setattr(pysam, "index", forbidden)
    out = tmp_path / "tracks"
    df = al.io.write_bigwig(
        obs,
        bam=sample,
        out_dir=out,
        barcode_key="code",
        groupby="kind",
        groups=["E"],
        normalization="per_1000_cells",
    )
    assert df.n_cells.tolist() == [2] and df.bam.isna().all()
    assert not list(out.glob("*.bam*"))
    np.testing.assert_equal(values(out / df.bigwig.iloc[0])[3:6], [1000, 1500, 1000])


def test_bulk_includes_untagged_and_respects_flag_mask(tmp_path, sample):
    def export(name, **kwargs):
        dest = tmp_path / name
        manifest = al.io.write_bigwig(bam=sample, out_dir=dest, **kwargs)
        return values(dest / manifest.bigwig.iloc[0])

    raw = export("raw")
    assert raw[9] == 1  # Only the untagged read aligns here.
    assert raw[10] == 0 and export("custom", exclude_flags=0)[10] == 4
    np.testing.assert_array_equal(
        export("scaled", normalization="per_1000_cells", n_cells=8), raw * 125
    )
    with pytest.raises(ValueError):
        export("invalid", normalization="per_1000_cells")
    assert not (tmp_path / "invalid").exists()
    with pytest.raises(ValueError):
        export("none", normalization=None)


def test_repeated_barcodes_are_sample_local(tmp_path):
    bams = {
        s: make_bam(tmp_path / f"{s}.bam", [("A", 0, pos, "10M", 0, 60)], tag="BC")
        for s, pos in [("X", 1), ("Y", 30)]
    }
    obs = pd.DataFrame({"barcode": ["A", "A"], "kind": ["one", "two"], "batch": ["X", "Y"]})
    out = tmp_path / "split"
    opts = dict(groupby="kind", barcode_key="barcode", barcode_tag="BC", sample_key="batch")
    df = al.io.split_bam(obs, bam=bams, out_dir=out, **opts)
    assert df.set_index("sample").group.to_dict() == {"X": "one", "Y": "two"}
    assert df.bigwig.isna().all() and not list(out.glob("*.bw"))
    for row in df.itertuples(index=False):
        with pysam.AlignmentFile(out / row.bam) as f:
            assert [r.reference_start for r in f.fetch("a")] == [{"X": 1, "Y": 30}[row.sample]]
    with pytest.raises(ValueError):
        al.io.split_bam(obs, bam=dict.fromkeys(bams, bams["X"]), out_dir=tmp_path / "dup", **opts)


def test_sort_repair_and_atomic_publication(tmp_path):
    obs = pd.DataFrame({"kind": ["x"]}, index=["A"])
    rows = [("A", 0, i, "3M", 0, 30) for i in [30, 1]]
    bam = make_bam(tmp_path / "wrong.bam", rows)
    dest = tmp_path / "out"
    with pytest.raises(ValueError):
        al.io.split_bam(obs, bam=bam, out_dir=dest, groupby="kind", bigwig=True)
    assert not dest.exists()
    for i, how in enumerate([True, None]):
        if how is None:
            bam = make_bam(tmp_path / "unsorted.bam", rows, sort="unsorted")
        folder = tmp_path / f"repair{i}"
        folder.mkdir()
        table = al.io.split_bam(obs, bam=bam, out_dir=folder, groupby="kind", bigwig=True, sort=how)
        with pysam.AlignmentFile(folder / table.bam.iloc[0]) as f:
            assert [r.reference_start for r in f.fetch("a")] == [1, 30]
        assert values(folder / table.bigwig.iloc[0]).sum() == 6
        with pytest.raises(FileExistsError):
            al.io.split_bam(obs, bam=bam, out_dir=folder, groupby="kind")


def test_streaming_flush_preserves_spliced_tail(tmp_path):
    rows = [(None, 0, 0, "3M46000N4M", 0, 60)]
    rows.extend((None, 0, i, "1M", 0, 60) for i in range(0, 49000, 2))
    source = make_bam(tmp_path / "runs.bam", rows, length=50000)
    expected = np.zeros(50000)
    expected[:3] += 1
    expected[46003:46007] += 1
    expected[:49000:2] += 1
    out = tmp_path / "tracks"
    table = al.io.write_bigwig(bam=source, out_dir=out)
    np.testing.assert_array_equal(values(out / table.bigwig.iloc[0]), expected)


def test_large_reference_uses_csi(tmp_path):
    source = make_bam(tmp_path / "large.bam", [("A", 0, 550000000, "10M", 0, 60)], length=600000000)
    obs = pd.DataFrame({"kind": ["x"]}, index=["A"])
    folder = tmp_path / "csi"
    df = al.io.split_bam(obs, bam=source, out_dir=folder, groupby="kind")
    assert df["index"].iloc[0].endswith(".csi")
    with pysam.AlignmentFile(folder / df.bam.iloc[0]) as f:
        assert len(list(f.fetch("a", 550000000, 550000001))) == 1


@pytest.mark.parametrize(
    "kwargs",
    [
        {"barcode_tag": "XX"},
        {"groups": ["zzz"]},
        {"barcode_tag": "bad"},
        {"min_mapq": -1, "bigwig": True},
        {"bigwig": True, "normalization": "bogus"},
        {"bigwig": True, "normalization": None},
        {"threads": 0},
        {"min_mapq": 1},
    ],
)
def test_invalid_inputs_leave_no_outputs(tmp_path, sample, kwargs):
    obs = pd.DataFrame({"kind": ["x"]}, index=["B"])
    with pytest.raises(ValueError):
        al.io.split_bam(obs, bam=sample, out_dir=tmp_path / "bad", groupby="kind", **kwargs)
    assert not (tmp_path / "bad").exists()


def test_ambiguous_names_and_barcodes(tmp_path, sample):
    out = tmp_path / "out"
    with pytest.raises(ValueError):
        al.io.split_bam(
            pd.DataFrame({"kind": ["x", "y"]}, index=["A-1", "A-2"]),
            bam=sample,
            out_dir=out,
            groupby="kind",
            strip_suffix=True,
        )
    with pytest.raises(ValueError):
        al.io.split_bam(
            pd.DataFrame({"kind": ["x y", "x/y"]}, index=["A-1", "B"]),
            bam=sample,
            out_dir=out,
            groupby="kind",
        )
    assert not out.exists()
