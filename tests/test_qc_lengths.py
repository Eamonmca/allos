"""Numerical checks for length distributions, references and abundance weighting."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

import allos as al


@pytest.fixture
def counts():
    # The second Myl6 transcript version has no model. Pkm is measured but undetected.
    columns = [
        "ENSMUST00000164181.1",
        "ENSMUST00000164181.2",
        "ENSMUST00000218127.1",
        "ENSMUST00000163694.3",
    ]
    matrix = pd.DataFrame([[2, 99, 2, 0], [1, 0, 0, 0]], index=["a", "b"], columns=columns)
    data = al.io.from_counts(
        matrix, gene_symbols=dict(zip(columns, ["Myl6"] * 3 + ["Pkm"], strict=True))
    )
    data.layers["umi"] = data.layers.pop("counts")
    data.X = np.ones(data.shape)
    return data


@pytest.mark.parametrize(
    ("weighted", "shares", "median"), [(False, [50, 50], 0.678), (True, [60, 40], 0.665)]
)
def test_length_weights_exclude_unmatched_and_undetected(counts, weighted, shares, median):
    with pytest.warns(UserWarning, match="Matched 3"):
        al.pp.annotate_transcripts(counts, al.datasets.mouse_gtf())
    fig = al.pl.transcript_lengths(counts, layer="umi", weight_by_counts=weighted)
    try:
        ax = fig.axes[0]
        np.testing.assert_allclose([p.get_height() for p in ax.patches if p.get_height()], shares)
        assert "2 / 3" in ax.get_title(loc="left")
        np.testing.assert_allclose(ax.lines[0].get_xdata(), median)
    finally:
        plt.close(fig)


def test_bias_uses_measured_models_or_explicit_reference(counts):
    td = al.io.read_gtf(al.datasets.mouse_gtf())
    fig = al.pl.length_bias(counts, layer="umi", transcript_data=td)
    try:
        labels = [t.get_text() for t in fig.legends[0].texts]
        assert f"({len(td)})" in labels[0] and "2 / 3" in labels[1]
    finally:
        plt.close(fig)
    with pytest.warns(UserWarning, match="Matched 3"):
        al.pp.annotate_transcripts(counts, td)
    fig = al.pl.length_bias(counts, layer="umi", min_counts=3)
    try:
        _, ratio, cdf = fig.axes
        # The short bin contains both Myl6 models but only one reaches 3 counts.
        np.testing.assert_allclose(ratio.collections[0].get_offsets()[:, 1], [1.5, 0])
        np.testing.assert_allclose(cdf.lines[0].get_ydata(), [0, 1 / 3, 2 / 3, 1, 1])
        np.testing.assert_allclose(cdf.lines[1].get_ydata(), [0, 1, 1])
    finally:
        plt.close(fig)
    counts.uns["allos"]["gtf_sha256"] = "unrelated"
    with pytest.raises(ValueError, match="GTF"):
        al.pl.length_bias(counts, layer="umi", transcript_data=td)


def test_length_plots_with_no_detections_or_a_single_model():
    data = al.datasets.mouse_spatial()
    al.pp.annotate_transcripts(data, al.datasets.mouse_gtf())
    j = data.layers["counts"].nonzero()[1][0]
    for plot in (al.pl.transcript_lengths, al.pl.length_bias):
        for threshold in (1, 100000):
            fig = plot(data[:, [j]], min_counts=threshold)
            try:
                fig.canvas.draw()
                if threshold > 1:
                    assert "No detected models" in fig.axes[0].texts[0].get_text()
            finally:
                plt.close(fig)
