"""One definition of depth across BAM, BigWig, plots and junction counts."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyBigWig
import pysam
import pytest

import allos as al


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def test_myl6_roundtrip_and_scaled_arcs(tmp_path):
    bam, cells = al.datasets.mouse_bam()
    td = al.io.read_gtf(al.datasets.mouse_gtf())
    options = dict(bam=bam, groupby="cell_type", groups=["radial glia"])
    raw = al.get.coverage(cells, "Myl6", transcript_data=td, **options)
    options["normalization"] = "per_1000_cells"
    scaled = al.get.coverage(cells, "Myl6", transcript_data=td, **options)
    pd.testing.assert_frame_equal(raw.junctions, scaled.junctions)
    scale = 1000 / cells.cell_type.eq("radial glia").sum()
    np.testing.assert_allclose(scaled.depth, raw.depth * scale)
    table = al.io.write_bigwig(cells, out_dir=tmp_path, **options)
    paths = {r.group: tmp_path / r.bigwig for r in table.itertuples()}
    signal = al.get.coverage(td, "Myl6", bigwig=paths)
    np.testing.assert_allclose(signal.depth, scaled.depth, rtol=1e-6)
    assert signal.depth.index.equals(raw.depth.index)
    assert signal.junctions.empty and signal.depth.attrs["normalization"] == "as_stored"
    direct = al.pl.coverage(cells, "Myl6", transcript_data=td, **options)
    saved = al.pl.coverage(td, "Myl6", bigwig=paths)
    assert "per 1,000" in direct.axes[-2].get_xlabel()
    assert not saved.axes[0].lines
    assert {t.get_text() for t in direct.axes[0].texts} == set(raw.junctions["count"].astype(str))
    np.testing.assert_allclose(
        sorted(max(line.get_ydata()) for line in direct.axes[0].lines),
        sorted(scale * raw.junctions["count"]),
    )
    np.testing.assert_allclose(
        direct.axes[0].collections[0].get_paths()[0].vertices,
        saved.axes[0].collections[0].get_paths()[0].vertices,
        rtol=1e-6,
    )
    widths = []
    for depth, junctions in (raw, scaled):
        ax = al.pl.coverage_tracks(td, "Myl6", depth=depth, junctions=junctions).axes[0]
        widths.append([line.get_linewidth() for line in ax.lines])
    np.testing.assert_allclose(*widths)
    signal.depth.attrs["chrom"] = "wrong"
    with pytest.raises(ValueError, match="chromosome"):
        al.pl.coverage_tracks(td, "Myl6", depth=signal.depth)


def write_bw(path, value=None, length=20):
    with pyBigWig.open(str(path), "w") as bw:
        bw.addHeader([("a", length)])
        if value is not None:
            bw.addEntries(["a"], [4], ends=[6], values=[value])
    return path


def test_sparse_fractional_bigwigs_and_exact_region(tmp_path):
    a = write_bw(tmp_path / "a.bw", 0.125)
    b = write_bw(tmp_path / "empty.bw")
    region = ("a", 3, 7)
    values = al.io.read_bigwig({"A": a, "B": b}, *region, fill_value=None)
    assert values.index.tolist() == [3, 4, 5, 6]
    assert values.B.isna().all() and values.A.isna().tolist() == [True, False, False, True]
    result = al.get.coverage(bigwig=a, region=region)
    assert result.depth.a.tolist() == [0, 0.125, 0.125, 0]
    ax, ruler = al.pl.coverage(bigwig=a, region=region, show=False)
    assert ax.get_yticks()[-1] == 0.125
    assert "a:4–7" == ruler.get_xlabel()
    assert not ax.lines
    assert ax.collections[0].get_paths()[0].vertices[:, 1].max() == 0.125


def test_bigwig_checks_and_signed_signal(tmp_path):
    bw = write_bw(tmp_path / "score.bw", -0.5)
    region = ("a", 0, 10)
    assert al.io.read_bigwig(bw, *region).score.min() == -0.5
    with pytest.raises(ValueError, match="non-negative"):
        al.get.coverage(bigwig=bw, region=region)
    for extra in (dict(groupby="cell"), dict(min_mapq=1), dict(normalization="per_1000_cells")):
        with pytest.raises(ValueError, match="already grouped"):
            al.pl.coverage(bigwig=bw, region=region, **extra)
    with pytest.raises(ValueError, match="exactly one"):
        al.get.coverage(bam="bad", bigwig=bw, region=region)
    with pytest.raises(ValueError, match="gene or a region"):
        al.pl.coverage(gene="Myl6", bigwig=bw, region=region)
    with pytest.raises(ValueError, match="unavailable"):
        al.io.read_bigwig(bw, "unknown", 0, 3)
    with pytest.raises(ValueError, match="reference lengths"):
        al.io.read_bigwig({"A": bw, "B": write_bw(tmp_path / "b.bw", length=21)}, *region)


def flagged_bam(path, barcodes):
    header = {"HD": {"SO": "coordinate"}, "SQ": [{"SN": "10", "LN": 140000000}]}
    with pysam.AlignmentFile(path, "wb", header=header) as out:
        for i, barcode in enumerate(barcodes):
            r = pysam.AlignedSegment(out.header)
            r.query_name = f"read{i}"
            r.flag = [0, 0x400, 0x200, 0x800][i]
            r.reference_id = 0
            r.reference_start = 128491000
            r.mapping_quality = 60
            r.cigarstring = "2M4N2M"
            r.set_tag("CB", barcode)
            out.write(r)
    pysam.index(str(path))
    return path


@pytest.mark.parametrize(("flags", "n"), [(None, 1), (0x904, 3), (0, 4)])
def test_shared_filters_and_bulk_region(tmp_path, flags, n):
    bam = flagged_bam(tmp_path / "test.bam", ["A"] * 4)
    td = al.io.read_gtf(al.datasets.mouse_gtf())
    obs = pd.DataFrame(index=["A"])
    region = ("10", 128491000, 128491008)
    coverage = al.get.coverage(bam=bam, region=region, exclude_flags=flags)
    assert coverage.depth["All reads"].tolist() == [n, n, 0, 0, 0, 0, n, n]
    assert coverage.junctions["count"].tolist() == [n]
    cells = al.io.read_bam_junctions(bam, obs, "Myl6", transcript_data=td, exclude_flags=flags)
    assert cells.layers["counts"].sum() == n
    folder = tmp_path / "bulk"
    rows = al.io.write_bigwig(bam=bam, out_dir=folder, exclude_flags=flags)
    np.testing.assert_array_equal(
        al.io.read_bigwig(folder / rows.bigwig[0], *region), coverage.depth
    )
    ax, _ = al.pl.read_structures(bam=bam, region=region, show=False, exclude_flags=flags)
    assert len(ax.collections[0].get_paths()) == n * 3


def test_no_local_hits_in_one_sample_and_tag_collisions(tmp_path):
    region = ("10", 128491000, 128491008)
    paths = {
        "A": flagged_bam(tmp_path / "a.bam", ["A-1", "A-2"]),
        "B": flagged_bam(tmp_path / "b.bam", ["B"]),
    }
    obs = pd.DataFrame({"sample": ["A", "B"]}, index=["A-1", "C"])
    with pytest.warns(UserWarning, match="zero reads"):
        result = al.get.coverage(obs, bam=paths, region=region, groupby="sample")
    assert result.depth.max().to_dict() == {"A": 1, "B": 0}
    opts = dict(bam=paths["A"], strip_suffix=True, exclude_flags=0)
    with pytest.raises(ValueError, match="collide"):
        al.get.coverage(obs.iloc[:1], region=region, **opts)
    with pytest.raises(ValueError, match="collide"):
        al.io.write_bigwig(obs.iloc[:1], out_dir=tmp_path / "out", **opts)
    assert not (tmp_path / "out").exists()
