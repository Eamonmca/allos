"""Interoperate with Scanpy figures without global plotting state or edits to counts."""

import matplotlib.colors as colors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.collections import PathCollection

import allos as al


@pytest.fixture
def cells():
    data = al.datasets.mouse_e18("s190")
    data.obs["batch"] = pd.Categorical(["B", "A"] * 95, categories=["A", "B"])
    data.uns["batch_colors"] = ["#2574a3", "#9b548d"]
    data.X = None
    yield data
    plt.close("all")


def test_color_and_axes_follow_categories_without_mutation(cells):
    fig, (left, right) = plt.subplots(1, 2)
    original = cells.obs.copy()
    plotted = al.pl.qc_scatter(cells, color="batch", ax=left, show=False)
    assert plotted is left
    assert [t.get_text() for t in left.get_legend().get_texts()] == ["A", "B"]
    for dots, color in zip(left.collections, cells.uns["batch_colors"], strict=True):
        assert colors.to_hex(dots.get_facecolor()[0]) == color
    hist = al.pl.qc_metrics(cells, metrics="total_counts", ax=right, show=False)
    assert hist is right and fig.axes == [left, right]
    assert plt.get_fignums() == [fig.number]
    pd.testing.assert_frame_equal(cells.obs, original)
    assert cells.X is None


def test_stripplot_reproducible_in_caller_axes(cells):
    fig, axes = plt.subplots(1, 2)
    offsets = []
    state = np.random.get_state()
    for ax in axes:
        result = al.pl.qc_metrics(
            cells,
            "batch",
            groups=["B", "A"],
            metrics="total_counts",
            kind="violin",
            palette={"A": "blue", "B": "red"},
            stripplot=True,
            ax=ax,
            show=False,
        )
        assert result is ax and ax.get_xticklabels()[0].get_text().startswith("B")
        dots = [p.get_offsets() for p in ax.collections if isinstance(p, PathCollection)]
        assert [len(d) for d in dots] == [95, 95]
        offsets.append(np.concatenate(dots))
    assert len(fig.axes) == 2
    np.testing.assert_array_equal(*offsets)
    np.testing.assert_array_equal(np.random.get_state()[1], state[1])


def test_summary_axes_continuous_color_and_show(cells, monkeypatch):
    axes = al.pl.qc_metrics(cells, groupby="batch", show=False)
    assert len(axes) == 4 and axes == axes[0].figure.axes[1:]
    cells.obs["score"] = np.arange(len(cells))
    ax = al.pl.qc_scatter(cells, color="score", show=False)
    np.testing.assert_array_equal(ax.collections[0].get_array(), cells.obs.score)
    shown = []
    monkeypatch.setattr(plt, "show", lambda: shown.append(True))
    assert al.pl.qc_metrics(cells, show=True) is None and shown == [True]
    with pytest.raises(ValueError, match="one metric"):
        al.pl.qc_metrics(cells, ax=ax)
    with pytest.raises(ValueError, match="palette"):
        al.pl.qc_metrics(cells, "batch", palette={"A": "red"})


def test_grouped_comparison_uses_exact_quartiles(cells):
    table = al.get.compare_qc(cells, "batch", min_counts=15)
    fig = al.pl.compare_qc(cells, "batch", min_counts=15)
    ax = fig.axes[0]
    assert f"{table.iloc[0].pct_obs_kept:.1f}%" in [t.get_text() for t in ax.texts]
    start, end = [
        c.get_segments()[0]
        for c in ax.collections
        if c.get_linewidth()[0] == 3 and c.get_segments()[0][0, 1] > 0
    ][:2]
    track, interval = start[:, 0], end[:, 0]
    q = (interval - track[0]) / np.ptp(track) * table.q75_counts.max()
    np.testing.assert_allclose(q, table.iloc[0][["q25_counts", "q75_counts"]])


def test_scanpy_and_allos_on_one_figure(cells):
    sc = pytest.importorskip("scanpy")
    al.pp.calculate_qc_metrics(cells, inplace=True)
    fig, (left, right) = plt.subplots(1, 2)
    al.pl.qc_scatter(cells, color="batch", ax=left, show=False)
    sc.pl.violin(
        cells,
        keys="allos_n_transcripts_by_counts",
        groupby="batch",
        ax=right,
        stripplot=False,
        show=False,
    )
    fig.canvas.draw()
    assert len(fig.axes) == 2 and left.collections and right.collections
