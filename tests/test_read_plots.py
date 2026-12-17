"""Compare the rendered geometry with the bundled BAM and GTF independently."""

from collections import Counter

import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pysam
import pytest
from matplotlib.colors import to_hex

import allos as al


@pytest.fixture
def example():
    bam, cells = al.datasets.mouse_bam()
    td = al.io.read_gtf(al.datasets.mouse_gtf())
    yield cells, dict(bam=bam, transcript_data=td)
    plt.close("all")


def _paths(artist):
    for path in artist.get_paths():
        x, y = path.vertices.T
        yield x.min(), x.max(), int(np.ptp(y) > 0)


def test_myl6_render_matches_every_base_and_splice(example):
    cells, opts = example
    td = opts["transcript_data"]
    models = [td.arrays(t)["exons"] for t in td.get_transcripts_by_gene_name("Myl6")]
    start, end = np.min(np.vstack(models)) - 60, np.max(np.vstack(models)) + 60
    steps = np.full(end - start, 0.3)
    for exons in models:
        for u, v in exons:
            steps[u - start : v - start] = 1
    x = np.r_[0, steps.cumsum()]
    x /= x[-1]
    midpoints = (x[1:] + x[:-1]) / 2
    groups = cells.cell_type.unique().tolist()
    opts.update(groupby="cell_type", groups=groups)
    depth = al.pl.coverage(cells, "Myl6", **opts)
    reads = al.pl.read_structures(cells, "Myl6", **opts)
    with pysam.AlignmentFile(opts["bam"]) as src:
        records = list(src.fetch("10", start, end))
        for name, ax, row in zip(groups, depth.axes[:-2], reads.axes[:-2], strict=True):
            batch = [r for r in records if cells.at[r.get_tag("CB"), "cell_type"] == name]
            hits = src.find_introns(iter(batch))
            expected = np.zeros(end - start)
            intervals = []
            for read in batch:
                # Continuous runs of aligned reference bases extend across insertions.
                aligned = np.zeros(end - start, dtype=int)
                for a, b in read.get_blocks():
                    aligned[a - start : b - start] = 1
                expected += aligned
                changes = np.flatnonzero(np.diff(aligned, prepend=0, append=0))
                intervals.extend((x[i], x[j], 1) for i, j in changes.reshape(-1, 2))
                for a, b in src.find_introns(iter([read])):
                    intervals.append((x[a - start], x[b - start], 0))
            np.testing.assert_allclose(
                sorted(_paths(row.collections[0])), sorted(intervals), atol=1e-10
            )
            # Sample the step function between adjacent reference boundaries.
            points = ax.collections[0].get_paths()[0].vertices
            observed = np.zeros_like(expected)
            for (x1, y1), (x2, y2) in zip(points[:-1], points[1:], strict=True):
                if y1 == y2 and x2 > x1:
                    observed[(x1 < midpoints) & (midpoints < x2)] = y1
            np.testing.assert_array_equal(observed, expected)
            arcs = sorted(
                (min(line.get_xdata()), max(line.get_xdata()), max(line.get_ydata()))
                for line in ax.lines
            )
            np.testing.assert_allclose(
                arcs, sorted((x[a - start], x[b - start], n) for (a, b), n in hits.items())
            )
            assert Counter(int(t.get_text()) for t in ax.texts) == Counter(hits.values())
            assert [t.get_text() for t in ax.get_yticklabels()] == ["0", "4", "8"]
            np.testing.assert_allclose(
                ax.collections[0].get_facecolor()[0], row.collections[0].get_facecolor()[0]
            )
    for fig in (depth, reads):
        assert [t.get_text() for t in fig.texts] == groups
        assert [t.get_text() for t in fig.axes[-1].texts] == ["Myl6 | Myl6-201", "Myl6 | Myl6-206"]
        for artist, exons in zip(fig.axes[-1].collections, models, strict=True):
            np.testing.assert_allclose([p[:2] for p in _paths(artist)], x[exons - start])
        assert len({(a.get_position().x0, a.get_position().x1) for a in fig.axes}) == 1
        assert "(−)" in fig.axes[-2].get_xlabel()
    np.testing.assert_allclose(depth.axes[-2].get_xticks(), reads.axes[-2].get_xticks())


def test_rank_saved_models_without_changing_reads(example, tmp_path):
    cells, opts = example
    td = opts["transcript_data"]
    ids = td.get_transcripts_by_gene_name("Myl6")
    # Artificial transcript counts make the second model rank first. X favours the first.
    counts = np.tile([1, 3], (len(cells), 1))
    obs = cells.reset_index(drop=True).rename(index=str)
    obs["cell_type"] = obs.cell_type.astype("category")
    data = ad.AnnData(
        counts[:, ::-1].copy(),
        obs=obs,
        var=pd.DataFrame({"gene_symbol": "Myl6"}, index=ids),
        layers={"counts": counts},
    )
    data.uns["cell_type_colors"] = ["#184725"] * len(obs.cell_type.cat.categories)
    al.pp.annotate_transcripts(data, td)
    data.write_h5ad(tmp_path / "test.h5ad")
    data = ad.read_h5ad(tmp_path / "test.h5ad")
    kw = dict(
        bam=opts["bam"],
        barcode_key="barcode",
        groupby="cell_type",
        groups=["radial glia"],
        show=False,
    )
    gene_id = td.get_transcript_info(ids[0])["gene_id"]
    ranked = al.pl.coverage(data, gene_id, top_n=1, **kw)
    explicit = al.pl.coverage(data, "Myl6", transcripts=ids, show_junctions=False, **kw)
    assert [t.get_text() for t in ranked[-1].texts] == ["Myl6 | Myl6-206"]
    assert len(explicit[-1].collections) == 2 and not explicit[0].lines
    assert to_hex(ranked[0].collections[0].get_facecolor()[0]) == "#184725"
    np.testing.assert_array_equal(
        ranked[0].collections[0].get_paths()[0].vertices,
        explicit[0].collections[0].get_paths()[0].vertices,
    )
    assert np.array_equal(data.layers["counts"], counts)


def test_read_limit_zero_evidence_and_uncompressed_axis(example):
    cells, opts = example
    cells.loc["none"] = ["none", "empty", "s190"]
    first, empty, ruler, models = al.pl.read_structures(
        cells,
        "Myl6",
        groupby="cell_type",
        groups=["radial glia", "empty"],
        max_reads=3,
        padding=0,
        intron_scale=1,
        top_n=None,
        show=False,
        **opts,
    )
    ys = {
        p.vertices[:, 1].min() for p in first.collections[0].get_paths() if np.ptp(p.vertices[:, 1])
    }
    assert len(ys) == 3 and not empty.collections
    assert "compressed" not in ruler.get_xlabel()
    assert len(models.collections) == 2
    pooled = al.pl.coverage(cells, "Myl6", **opts)
    assert "38" in {t.get_text() for t in pooled.axes[0].texts}
    zero = al.pl.coverage(cells, "Myl6", groupby="cell_type", groups="empty", **opts)
    assert not zero.axes[0].lines and zero.axes[0].get_ylim()[1] > 0


def test_read_plot_input_checks(example):
    cells, opts = example
    with pytest.raises(TypeError, match="transcript_data"):
        al.pl.coverage(cells, "Myl6", bam=opts["bam"])
    with pytest.raises(ValueError, match="No matching transcript"):
        al.pl.read_structures(cells, "unknown", **opts)
    for key, value in (
        ("padding", -2),
        ("max_reads", 0),
        ("top_n", True),
        ("intron_scale", 0),
        ("transcripts", "missing"),
    ):
        with pytest.raises(ValueError, match=key):
            al.pl.read_structures(cells, "Myl6", **opts, **{key: value})


def test_group_labels_fit_narrow_figure(example):
    cells, opts = example
    fig = al.pl.coverage(cells, "Myl6", groupby="cell_type", figsize=(8, 6), **opts)
    fig.canvas.draw()
    for label, ax in zip(fig.texts, fig.axes[:-2], strict=True):
        box = label.get_window_extent()
        assert box.x0 > 0
        assert box.x1 < min(t.get_window_extent().x0 for t in ax.get_yticklabels())
