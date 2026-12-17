"""Sparse locus extraction and structural junction plots in genomic coordinates."""

from io import BytesIO

import anndata as ad
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from scipy import sparse
import zarr

from allos.atlas_plots import junction_structure_table, plot_junction_structure
from allos.junctions import JunctionStore


MODELS = {"ENSMUST00001.1": [(10, 20), (35, 40), (50, 60)], "ENSMUST00002.2": [(50, 60), (10, 20)]}
SUPPORT = {(20, 35): 12, (20, 50): 10, (21, 50): 7, (40, 50): 7, (31, 35): 0, (20, 80): 900}
SICELORE = "sicelore_exon_boundaries"


def write_sample(path, fmt="csc", *, labels=None, dtype=np.int32):
    labels = labels or ["A:20-36", "AA:20-36", "A:20-51", "A:5-86", "A:40-51"]
    values = np.zeros((802, len(labels)), dtype=dtype)
    values[[0, 1, 527, 801]] = np.arange(4 * len(labels)).reshape(4, -1) + 1
    matrix = sparse.csc_matrix(values).asformat(fmt)
    ad.AnnData(
        matrix,
        obs=pd.DataFrame(index=[f"c{i}" for i in range(len(values))]),
        var=pd.DataFrame(index=labels),
    ).write_zarr(path)
    return values


@pytest.mark.parametrize("fmt", ["csr", "csc"])
@pytest.mark.parametrize("convention,stop", [(SICELORE, 50), ("0-based-half-open", 51)])
def test_locus_exact_prefix_convention_and_cell_order(tmp_path, fmt, convention, stop):
    path = tmp_path / "sample.zarr"
    values = write_sample(path, fmt)
    reader = JunctionStore(path, coordinate_system=convention)
    positions = [801, 0, 527, 1, 200]
    names = [f"c{i}" for i in positions]
    out = reader.read("A", (20, stop), cells=names)
    assert sparse.issparse(out.X)
    assert list(out.obs_names) == names
    assert out.var.start.tolist() == [20, 20, 40]
    assert out.var.end.tolist() == [stop - 15, stop, stop]
    assert out.uns["coordinate_system"] == "0-based-half-open"
    np.testing.assert_array_equal(out.X.toarray(), values[positions][:, [0, 2, 4]])
    assert reader.read("A", (20, stop - 1)).n_vars == 1
    assert reader.read("missing", (0, 300)).shape == (802, 0)
    assert reader.read("A", (0, 300), cells=[]).shape == (0, 4)
    for invalid in (["missing"], ["c1", "c1"]):
        with pytest.raises(ValueError, match="distinct cells"):
            reader.read("A", (0, 300), cells=invalid)


def test_zarr_rejects_bad_coordinates_provenance_and_counts(tmp_path):
    path = tmp_path / "bad.zarr"
    write_sample(path, labels=["A:20-21"])
    with pytest.raises(ValueError, match="Invalid intron"):
        JunctionStore(path, coordinate_system=SICELORE)
    other = tmp_path / "other.zarr"
    write_sample(other, dtype=np.float32)
    with pytest.raises(ValueError, match="integer"):
        JunctionStore(other, coordinate_system=SICELORE)
    valid = tmp_path / "counts.zarr"
    write_sample(valid)
    root = zarr.open_group(str(valid), mode="a")
    root.attrs["allos_junctions"] = {"coordinate_system": SICELORE}
    with pytest.raises(ValueError, match="conflicts"):
        JunctionStore(valid, coordinate_system="0-based-half-open")
    root["X/data"][0] = -1
    with pytest.raises(ValueError, match="non-negative"):
        JunctionStore(valid, coordinate_system=SICELORE).read("A", (0, 60))


def test_exact_adjacency_and_rank_before_genomic_sort():
    table = junction_structure_table(MODELS, SUPPORT)
    assert list(table.itertuples(index=False, name=None)) == [
        (20, 35, 12, ("ENSMUST00001.1",)),
        (20, 50, 10, ("ENSMUST00002.2",)),
        (21, 50, 7, ()),
        (40, 50, 7, ("ENSMUST00001.1",)),
    ]
    # A skip across a cassette exon is absent from the model with that exon, even though
    # each individual boundary occurs elsewhere in that transcript.
    first = junction_structure_table(MODELS, dict(reversed(list(SUPPORT.items()))), limit=3)
    assert first.equals(table.iloc[:3])
    with pytest.raises(ValueError, match="non-negative"):
        junction_structure_table(MODELS, {(20, 35): -1})
    with pytest.raises(ValueError, match="No supported"):
        plot_junction_structure("A", "chr1", MODELS, {(60, 70): 3}, strand=1)


@pytest.mark.parametrize("strand", [1, -1])
@pytest.mark.parametrize("highlight", [None, "differences"])
def test_bridges_match_model_pixels_and_support_scale(strand, highlight):
    fig, table = plot_junction_structure("A", "chr1", MODELS, SUPPORT, strand=strand, highlight=highlight)
    try:
        fig.canvas.draw()
        models, membership, bars = fig.axes
        bridges = [p for p in models.patches if p.get_gid() == "splice-bridge"]
        exons = [p for p in models.patches if p.get_gid() == "model-exon"]
        assert len(bridges) == 4 and len(exons) == 5
        a, b = bridges[0].get_path().vertices[[0, -1], 0]
        np.testing.assert_allclose([a, b], [exons[0].get_x() + exons[0].get_width(), exons[1].get_x()])
        assert "20 – 36" in [t.get_text() for t in models.texts]
        assert sum(line.get_gid() == "match" for line in membership.lines) == 3
        widths = np.array([bar.get_width() for bar in bars.patches])
        np.testing.assert_allclose(widths / widths.max(), table.support / table.support.max())
        assert [t.get_text() for t in bars.texts if t.get_gid() == "support-count"] == [
            "12",
            "10",
            "7",
            "7",
        ]
        for fmt in ("pdf", "svg"):
            fh = BytesIO()
            fig.savefig(fh, format=fmt)
            assert fh.tell() > 1000
    finally:
        plt.close(fig)


def test_dense_models_summarize_all_matches_without_dropping_identifiers():
    rows = {f"T{i}": [(10, 20), (35, 40)] for i in range(12)}
    fig, table = plot_junction_structure("A", "chr1", rows, {(20, 35): 17}, strand="-")
    try:
        assert "12/12" in [text.get_text() for text in fig.axes[1].texts]
        assert table.transcripts[0] == tuple(rows)
    finally:
        plt.close(fig)


def test_feature_cache_is_scoped_to_names_order_and_coordinates(tmp_path, monkeypatch):
    folder, source = tmp_path / "cache", tmp_path / "origin.zarr"
    write_sample(source)

    def read(path, coordinate=SICELORE):
        return JunctionStore(path, coordinate_system=coordinate, cache_dir=folder).read("A", (0, 60))

    out = read(source)
    with monkeypatch.context() as m:

        def fail(*args):
            raise AssertionError("Rebuilt a matching feature index")

        m.setattr(JunctionStore, "_build_index", fail)
        assert read(source).var.equals(out.var)
    assert read(source, "0-based-half-open").var.end.tolist() == [36, 51, 51]
    other = tmp_path / "other.zarr"
    write_sample(other, labels=["B:20-36", "A:20-51", "A:20-36"])
    assert read(other).var.end.tolist() == [50, 35]
    assert len(list(folder.glob("*.npz"))) == 3


def test_linear_mode_preserves_short_intron_and_auto_separates_endpoints():
    exons = {"a": [(0, 1000), (1001, 2001)]}
    widths = []
    for mode in (1, "auto"):
        fig, _ = plot_junction_structure("A", "chr1", exons, {(1000, 1001): 2}, strand=1, intron_scale=mode)
        try:
            (bridge,) = [p for p in fig.axes[0].patches if p.get_gid() == "splice-bridge"]
            points = bridge.get_path().vertices
            widths.append(points[-1, 0] - points[0, 0])
        finally:
            plt.close(fig)
    assert widths[0] == pytest.approx(1 / 2001)
    assert widths[1] > 0.01


@pytest.mark.parametrize("strand", [1, -1])
def test_unique_colors_use_exact_displayed_membership_without_changing_support(strand):
    models = dict(MODELS, ENSMUST00003=[(10, 20), (35, 40), (54, 60)])
    totals = dict(zip(models, [120, 100, 6]))
    fig, table = plot_junction_structure(
        "A", "chr1", models, SUPPORT, strand=strand, color_unique=True, transcript_counts=totals
    )
    try:
        fig.canvas.draw()
        pd.testing.assert_frame_equal(table, junction_structure_table(models, SUPPORT))
        models_ax, _, bars = fig.axes
        bridges = [p.get_edgecolor() for p in models_ax.patches if p.get_gid() == "splice-bridge"]
        support_colors = [p.get_facecolor() for p in bars.patches if p.get_gid() == "support-bar"]
        model_colors = [p.get_facecolor() for p in bars.patches if p.get_gid() == "transcript-bar"]
        assert bridges == support_colors
        assert bridges[0] not in model_colors and bridges[2] not in model_colors
        assert bridges[0] != bridges[2]
        assert bridges[1] == model_colors[1] and bridges[3] == model_colors[0]
        assert [t.get_text() for t in bars.texts if t.get_gid() == "transcript-count"] == [
            "120",
            "100",
            "6",
        ]
        ends = {
            t.get_text(): t.get_position()[0]
            for t in fig.texts
            if t.get_gid() in {"transcript-end--5", "transcript-end--3"}
        }
        assert (ends["5′"] < ends["3′"]) == (strand == 1)
    finally:
        plt.close(fig)


def test_one_transcript_is_insufficient_for_specificity():
    fig, _ = plot_junction_structure(
        "A",
        "chr1",
        {"t": MODELS["ENSMUST00001.1"]},
        SUPPORT,
        strand="+",
        color_unique=True,
        transcript_counts={"t": 0},
    )
    try:
        bridge = next(p for p in fig.axes[0].patches if p.get_gid() == "splice-bridge")
        exon = next(p for p in fig.axes[0].patches if p.get_gid() == "model-exon")
        assert bridge.get_edgecolor() != exon.get_facecolor()
        assert fig.axes[-1].patches[0].get_width() == 0
    finally:
        plt.close(fig)
