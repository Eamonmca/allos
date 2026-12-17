"""Publication settings, event labels and compact multi-panel figures."""

from io import BytesIO

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

import allos as al

MYL6 = ["ENSMUST00000164181.1", "ENSMUST00000218127.1"]


@pytest.fixture(scope="module")
def cells():
    data = al.datasets.mouse_e18("s951", annotate=True)
    # Synthetic groups exercise plotting without changing the bundled counts.
    data.obs["group"] = np.resize(["A", "B", "C"], data.n_obs)
    data.obs["sample"] = np.resize(["one", "two"], data.n_obs)
    return data


def test_figure_style_is_local_and_preserves_svg_text(cells, tmp_path):
    settings = {"font.family": ["serif"], "pdf.fonttype": 3, "svg.fonttype": "path"}
    with mpl.rc_context(settings):
        with al.pl.figure_style(font="DejaVu Sans", font_dir=tmp_path):
            assert mpl.rcParams["font.family"] == ["DejaVu Sans"]
            assert mpl.rcParams["pdf.fonttype"] == 42
            fig = al.pl.transcripts(cells, "Myl6", transcripts=MYL6)
            try:
                svg = BytesIO()
                fig.savefig(svg, format="svg")
                assert b"<text" in svg.getvalue() and b"DejaVu Sans" in svg.getvalue()
            finally:
                plt.close(fig)
        assert {k: mpl.rcParams[k] for k in settings} == settings


def test_figure_style_default_and_invalid_inputs(tmp_path):
    with al.pl.figure_style():
        assert mpl.rcParams["font.family"][0] in {"Arial", "Liberation Sans", "DejaVu Sans"}
    with pytest.raises(ValueError, match="unavailable"):
        al.pl.figure_style(font="Unavailable Allos Test Font")
    with pytest.raises(ValueError, match="font_dir"):
        al.pl.figure_style(font_dir=tmp_path / "missing")


@pytest.mark.parametrize("event,length", [("SE", "45 nt"), ("TES", "1 nt")])
def test_compact_transcripts_use_supplied_axis_and_label_one_region(cells, event, length):
    fig, (tracks, other) = plt.subplots(1, 2)
    try:
        result = al.pl.transcripts(
            cells, "Myl6", transcripts=MYL6, ax=tracks, show_axis=False, label_event=event
        )
        assert result is fig and fig.axes == [tracks, other]
        assert not other.has_data() and not tracks.get_title()
        labels = [t.get_text() for t in tracks.texts if t.get_text()]
        assert sorted(labels) == sorted([*MYL6, "665 nt", "691 nt", length])
        with pytest.raises(ValueError, match="figsize"):
            al.pl.transcripts(cells, "Myl6", ax=tracks, figsize=(5, 3))
    finally:
        plt.close(fig)


@pytest.mark.parametrize("event,count", [("SE", 0), ("MXE", 2)])
def test_event_label_refuses_missing_or_ambiguous_region(cells, event, count):
    before = plt.get_fignums()
    with pytest.raises(ValueError, match=rf"label_event.*found {count}"):
        al.pl.transcripts(cells, "Pkm", label_event=event)
    assert plt.get_fignums() == before


@pytest.mark.parametrize(
    "plot",
    [
        al.pl.isoform_heatmap,
        al.pl.isoform_dotplot,
        al.pl.isoform_violin,
        al.pl.isoform_stacked_bar,
        al.pl.isoform_replicates,
    ],
)
def test_grouped_plots_label_the_same_cassette_exon(cells, plot):
    extra = {"replicate": "sample"} if plot is al.pl.isoform_replicates else {}
    fig = plot(cells, "Myl6", "group", transcripts=MYL6, label_event="SE", **extra)
    try:
        assert [t.get_text() for t in fig.axes[0].texts].count("45 nt") == 1
    finally:
        plt.close(fig)


def test_compact_volcano_keeps_requested_pairs_on_one_row(cells):
    result = al.tl.switch_search(cells, "group", method="pooled")
    before = result.copy()
    pairs = [("B", "C"), ("A", "B")]
    labels = {"A": "Alpha", "B": "Beta"}
    fig = al.pl.switch_volcano(result, pairs=pairs, compact=True, labels=labels, ncols=2)
    try:
        fig.canvas.draw()
        left, right = fig.axes
        assert [left.get_title(), right.get_title()] == ["Beta vs C", "Alpha vs Beta"]
        assert left.get_position().y0 == pytest.approx(right.get_position().y0)
        assert left.get_position().x1 < right.get_position().x0
    finally:
        plt.close(fig)
    with pytest.raises(ValueError, match="ncols"):
        al.pl.switch_volcano(result, pairs=pairs, compact=True, ncols=1)
    pd.testing.assert_frame_equal(result, before)


@pytest.mark.parametrize("plot", [al.pl.isoform_embedding, al.pl.isoform_density])
def test_compact_maps_have_centered_ids_and_short_labels(plot):
    pytest.importorskip("scanpy")
    section = al.datasets.mouse_spatial(section="CBS1", panel="publication", annotate=True)
    fig = plot(section, "Clta", basis="spatial", top_n=3, compact=True, figsize=(6.72, 4.25))
    try:
        fig.canvas.draw()
        for track, panel in zip(fig.axes[:6:2], fig.axes[1:6:2], strict=True):
            labels = [t for t in track.texts if t.get_text()]
            assert labels[0].get_ha() == "center" and labels[0].get_text() in section.var_names
            assert labels[-1].get_text().endswith("% of spots")
            assert panel.yaxis_inverted()
            assert len(panel.collections[-1].get_offsets()) == section.n_obs
    finally:
        plt.close(fig)


def test_narrow_stacked_panel_separates_coordinates_and_ids():
    brain = al.datasets.mouse_spatial(section="CBS1", panel="publication", annotate=True)
    names = [name for name in brain.obs.region.unique() if name != "Outside"]
    codes = [f"R{i}" for i in range(len(names))]
    brain.obs["area"] = brain.obs.region.astype(str).map(dict(zip(names, codes, strict=True)))
    fig = al.pl.isoform_stacked_bar(
        brain, "Ypel3", "area", groups=codes, top_n=4, figsize=(6.73, 4.25)
    )
    try:
        fig.canvas.draw()
        track, panel = fig.axes
        ids = [t for t in track.texts if t.get_text() in brain.var_names]
        assert len(ids) == 4 and all(t.get_ha() == "center" for t in ids)
        assert all(t.get_window_extent().x1 < panel.bbox.x0 for t in ids)
        left, right = [t.get_window_extent() for t in track.texts if "′" in t.get_text()]
        assert left.x1 < right.x0
    finally:
        plt.close(fig)
