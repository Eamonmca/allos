"""Check the numbers drawn by QC plots, including empty and unmodelled groups."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

import allos as al

GROUPS = ["B", "A", "empty"]


@pytest.fixture
def panel():
    counts = pd.DataFrame(
        [[1, 1, 1, 0], [1, 4, 0, 0], [0, 0, 7, 0], [0, 0, 0, 0]],
        columns=["ENSMUST00000164181.1", "ENSMUST00000218127.1", "novel", "absent"],
        index=list("abcd"),
    )
    var = pd.DataFrame({"gene_symbol": ["Myl6", "Myl6", "Clta", "Pkm"]}, index=counts.columns)
    data = al.io.from_counts(counts, var=var)
    data.obs["group"] = ["A", "A", "B", "empty"]
    data.X = np.zeros(data.shape)
    with pytest.warns(UserWarning, match="Matched 2"):
        al.pp.annotate_transcripts(data, al.datasets.mouse_gtf())
    return data


@pytest.mark.parametrize(
    ("plot", "category", "expected"),
    [
        ("isoforms_per_gene", "1", [100, 50, 0]),  # One of two detected genes in A.
        ("transcript_biotypes", "No model", [100, 100 / 3, 0]),  # One of three transcripts.
    ],
)
def test_percentages_use_detected_features(panel, plot, category, expected):
    fig = getattr(al.pl, plot)(panel, "group", groups=GROUPS)
    try:
        bars = {
            c.get_label(): [b.get_width() for b in c]
            for ax in fig.axes
            for c in ax.containers
            if not c.get_label().startswith("_")
        }
        np.testing.assert_allclose(bars[category], expected)
        np.testing.assert_allclose(np.sum(list(bars.values()), axis=0), [100, 100, 0])
    finally:
        plt.close(fig)


def test_qc_percentiles_follow_requested_groups(panel):
    fig = al.pl.qc_metrics(panel, "group", groups=GROUPS, metrics=["total_counts"])
    try:
        lines = [line.get_xdata() for ax in fig.axes for line in ax.lines]
        np.testing.assert_allclose([xs[0] for xs in lines if len(xs) == 1], [7, 4, 0])
        # A has two observations with three and five counts.
        spans = [xs for xs in lines if len(xs) == 2 and xs[0] != xs[1]]
        np.testing.assert_allclose(sorted(spans, key=lambda x: x[0]), [[3.1, 4.9], [3.5, 4.5]])
    finally:
        plt.close(fig)


def test_lengths_use_distinct_detected_models_only(panel):
    fig = al.pl.transcript_lengths(panel, "group", groups=GROUPS)
    try:
        medians = [
            line.get_xdata()[0]
            for ax in fig.axes
            for line in ax.lines
            if len(line.get_xdata()) == 1
        ]
        # Only A has models. Each contributes once, regardless of its count.
        np.testing.assert_allclose(medians, [(665 + 691) / 2000])
    finally:
        plt.close(fig)


def test_all_qc_figures_align_groups_and_respect_stored_colours():
    data = al.datasets.mouse_spatial()
    al.pp.annotate_transcripts(data, al.datasets.mouse_gtf())
    data.obs["region"] = data.obs["region"].astype("category")
    labels = data.obs["region"].cat.categories
    data.uns["region_colors"] = [f"#{i + 20:02x}aa00" for i in range(len(labels))]
    groups = ["CA1/CA2", "Thalamus", "Isocortex-1"]
    bounds = []
    for plot in (
        al.pl.qc_metrics,
        al.pl.isoforms_per_gene,
        al.pl.transcript_lengths,
        al.pl.transcript_biotypes,
    ):
        fig = plot(data, "region", groups=groups)
        try:
            fig.canvas.draw()
            key = fig.axes[0]
            assert [t.get_text() for t in key.texts[::2]] == groups
            for name, patch in zip(groups, key.patches, strict=True):
                colour = data.uns["region_colors"][labels.get_loc(name)]
                assert patch.get_facecolor() == plt.matplotlib.colors.to_rgba(colour)
            for ax in fig.axes[1:]:
                for i in range(len(groups)):
                    assert ax.transData.transform((0, i))[1] == pytest.approx(
                        key.transData.transform((0, i))[1]
                    )
            bounds.append(
                [
                    *fig.get_size_inches(),
                    *fig.axes[1].get_position().bounds[:2],
                    *fig.get_tightbbox(fig.canvas.get_renderer()).bounds,
                ]
            )
        finally:
            plt.close(fig)
    for current in bounds[1:]:
        np.testing.assert_allclose(current, bounds[0], atol=0.02)
