"""Matched QC uses measured counts before the retained-model filter."""

import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

import allos as al


@pytest.fixture
def pair(tmp_path):
    counts = pd.DataFrame(
        [[99, 1, 25, 15, 10, 0], [0, 0, 25, 15, 10, 0], [0, 0, 25, 15, 10, 0]],
        columns=list("abcdef"),
        index=["i", "j", "k"],
    )
    var = pd.DataFrame(
        {"gene_symbol": list("GGHHGZ"), "gene_id": list("AABBCD")}, index=counts.columns
    )
    cells = al.io.from_counts(counts, var=var)
    gtf = tmp_path / "toy.gtf"
    gtf.write_text(
        "".join(
            f'1\t.\texon\t1\t{bp}\t.\t+\t.\ttranscript_id "{tid}"; gene_id "{row.gene_id}"; gene_name "{row.gene_symbol}";\n'
            for (tid, row), bp in zip(var.iterrows(), [200, 600, 400, 100, 800, 50], strict=True)
        )
    )
    al.pp.annotate_transcripts(cells, gtf)
    # Different row order and an unmatched control. C conflicts on symbol,
    # and D has zero counts on both platforms. Neither enters concordance.
    reference = ad.AnnData(
        np.zeros((4, 4)),
        obs=pd.DataFrame(index=["k", "i", "control", "j"]),
        var=pd.DataFrame(
            {"gene_id": list("CADB"), "gene_symbol": ["old", "G", "Z", "H"]},
            index=pd.Index(list("CADB"), name="gene_id"),
        ),
    )
    reference.layers["counts"] = np.array(
        [[2, 1, 0, 2], [4, 2, 0, 4], [100, 100, 100, 100], [8, 4, 0, 8]]
    )
    cells.X = np.zeros(cells.shape)
    return cells, reference


def test_overview_matches_observations_and_filters_only_model_panels(pair):
    cells, ref = pair
    before = ref.var.copy()
    fig = al.pl.qc_overview(cells, ref, labels=("Short", "Long"), title="Demo")
    try:
        fig.canvas.draw()
        depth, genes, *_, isoforms, lengths = fig.axes
        assert [text.get_text() for text in depth.texts] == ["10", "50"]
        assert [tick.get_text() for tick in depth.get_xticklabels()] == ["Short", "Long"]
        texts = [t.get_text() for t in fig.texts]
        assert "Demo  ·  3 matched cells" in texts
        assert "2 genes  ·  Pearson r = 1.000" in texts
        assert genes.collections[0].get_array().sum() == 2
        assert "3 genes  ·  4 transcript models" in texts
        assert [bar.get_height() for bar in isoforms.patches] == [2, 1, 0, 0]
        assert "4 transcripts  ·  249 assigned UMIs" in texts
        assert lengths.get_position().width > 0.9
        assert lengths.lines[0].get_xdata()[0] == 200
        assert sum(b.get_height() for b in lengths.patches) == pytest.approx(100)
        pd.testing.assert_frame_equal(ref.var, before)
        assert not cells.X.any() and not ref.X.any()
    finally:
        plt.close(fig)


def test_overview_can_use_another_layer_and_precomputed_coverage(pair):
    cells, ref = pair
    for data in pair:
        data.layers["raw"] = data.layers.pop("counts")
    p = pd.DataFrame({"Left": np.arange(101), "Right": np.ones(101)})
    fig = al.pl.qc_overview(
        cells, ref, layer="raw", min_pct_gene=1, gene_body=p, coverage_title="Sections"
    )
    try:
        fig.canvas.draw()
        assert "5 transcripts  ·  250 assigned UMIs" in [t.get_text() for t in fig.texts]
        assert "Sections" in [t.get_text() for t in fig.texts]
        lengths, coverage = fig.axes[-2:]
        assert lengths.get_position().x1 < coverage.get_position().x0
        np.testing.assert_array_equal(coverage.lines[0].get_ydata(), p.Left)
        assert [t.get_text().split()[-1] for t in coverage.legend_.texts] == ["21.22", "1.00"]
    finally:
        plt.close(fig)


def test_overview_handles_constant_counts_and_lengths(pair):
    cells, _ = pair
    one = cells[:1, :1].copy()
    fig = al.pl.qc_overview(one, al.get.gene_counts(one))
    try:
        fig.canvas.draw()
        assert "1 gene  ·  Pearson r = n/a" in [t.get_text() for t in fig.texts]
        assert max(b.get_height() for b in fig.axes[-1].patches) == 100
    finally:
        plt.close(fig)


def test_overview_rejects_mismatched_labels(pair):
    cells, ref = pair
    with pytest.raises(ValueError, match="obs_name"):
        al.pl.qc_overview(cells, ref[1:])
    ref.obs["sample"] = "B"
    cells.obs["sample"] = "A"
    with pytest.raises(ValueError, match="Conflicting sample"):
        al.pl.qc_overview(cells, ref)
    ref.obs["sample"] = "A"
    ref.var["gene_id"] = list("WXYZ")
    with pytest.raises(ValueError, match="matching keys"):
        al.pl.qc_overview(cells, ref)


def test_gene_body_uses_existing_axes_and_checks_positions():
    profiles = pd.DataFrame({"position_pct": range(101), "sample": np.zeros(101)})
    fig, ax = plt.subplots()
    try:
        assert al.pl.gene_body_coverage(profiles, ax=ax) is fig
        assert ax.legend_.texts[0].get_text().endswith("n/a")
        with pytest.raises(ValueError, match="0 to 100"):
            al.pl.gene_body_coverage(profiles.iloc[:-1])
        for bad in [np.nan, -1, np.inf]:
            with pytest.raises(ValueError, match="nonnegative"):
                al.pl.gene_body_coverage(profiles.assign(sample=bad))
    finally:
        plt.close(fig)
