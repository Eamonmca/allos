"""One set of changed bases shared by diagrams, usage plots, maps and BAM tracks."""

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.colors import to_hex
from matplotlib.patches import Rectangle

import allos as al
from allos.pl._scale import _scale


@pytest.fixture
def data():
    yield al.datasets.mouse_spatial(annotate=True)
    plt.close("all")


def coloured(ax):
    return [p for p in ax.patches if to_hex(p.get_facecolor()) in {"#0072b2", "#e69f00"}]


def bounds(ax):
    return sorted(
        set((round(p.get_x(), 7), round(p.get_x() + p.get_width(), 7)) for p in coloured(ax))
    )


def test_same_exons_on_every_grouped_plot(data):
    data.obs["batch"] = np.arange(data.n_obs) % 2
    data.obs["batch"] = data.obs["batch"].astype(str)
    kw = dict(highlight="MXE")
    model = al.pl.transcripts(data, "Snap25", "region", **kw)
    spans = bounds(model.axes[0])
    assert len(spans) == 2
    td = al.get.transcripts(data, gene="Snap25")
    events = al.get.transcript_events(data, "Snap25", "region")
    scale = _scale({i: td.arrays(i) for i in td.transcript_ids})
    np.testing.assert_allclose(
        spans, np.interp(events[events.event_type == "MXE"].regions.iloc[0], *scale), atol=1e-7
    )
    for plot in (
        al.pl.isoform_heatmap,
        al.pl.isoform_dotplot,
        al.pl.isoform_violin,
        al.pl.isoform_stacked_bar,
        al.pl.isoform_replicates,
    ):
        extra = {"replicate": "batch"} if plot == al.pl.isoform_replicates else {}
        fig = plot(data, "Snap25", "region", **kw, **extra)
        assert bounds(fig.axes[0]) == spans
    both = al.pl.transcripts(data, "Snap25", "region", highlight=True)
    assert bounds(both.axes[0]) == spans
    # Both terminal extensions belong to the same Snap25 transcript.
    assert {to_hex(p.get_facecolor()) for p in both.axes[0].patches} == {
        "#0072b2",
        "#e69f00",
        "#d7dfe4",
        "#b2d5e8",
    }
    assert len(bounds(al.pl.transcripts(data, "Snap25", highlight="TES").axes[0])) == 1


@pytest.mark.parametrize("layout", ["above", "left"])
@pytest.mark.parametrize("plot", [al.pl.isoform_embedding, al.pl.isoform_density])
def test_maps_match_standalone(data, layout, plot):
    pytest.importorskip("scanpy")
    alone = al.pl.transcripts(data, "Snap25", highlight="MXE")
    fig = plot(data, "Snap25", basis="spatial", layout=layout, highlight="MXE")
    views = [ax for ax in fig.axes if ax.get_label().startswith("structure-")]
    assert len(views) == 2
    assert sorted(b for ax in views for b in bounds(ax)) == bounds(alone.axes[0])


def test_assigned_counts_and_depth_do_not_depend_on_the_highlight(data):
    before = al.pl.isoform_heatmap(data, "Snap25", "region")
    after = al.pl.isoform_heatmap(data, "Snap25", "region", highlight=True, intron_scale=1)
    np.testing.assert_array_equal(
        before.axes[1].collections[0].get_array(), after.axes[1].collections[0].get_array()
    )
    bam, cells = al.datasets.mouse_bam()
    td = al.io.read_gtf(al.datasets.mouse_gtf())
    kw = dict(bam=bam, transcript_data=td, intron_scale="auto")
    for plot in (al.pl.coverage, al.pl.read_structures):
        base = plot(cells, "Myl6", **kw)
        marked = plot(cells, "Myl6", highlight="SE", **kw)
        for ax in (marked.axes[0], marked.axes[-1]):
            rects = [p for p in ax.patches if isinstance(p, Rectangle)]
            assert len(rects) == 1
            r = rects[0]
            m = {tid: td.arrays(tid) for tid in td.get_transcripts_by_gene_id("Myl6")}
            np.testing.assert_allclose(
                [r.get_x(), r.get_x() + r.get_width()],
                np.interp([128491719, 128491764], *_scale(m, padding=60)),
            )
        for p, q in zip(
            base.axes[0].collections[0].get_paths(),
            marked.axes[0].collections[0].get_paths(),
            strict=True,
        ):
            np.testing.assert_array_equal(p.vertices, q.vertices)


def test_invalid_options_and_missing_models(data):
    for option in (
        dict(highlight="not-an-event"),
        dict(highlight=True, top_n=1),
        dict(intron_scale=0),
    ):
        with pytest.raises(ValueError):
            al.pl.isoform_heatmap(data, "Snap25", "region", **option)
    with pytest.raises(ValueError, match="models"):
        al.pl.isoform_heatmap(al.datasets.mouse_spatial(), "Snap25", "region", highlight=True)
