"""Protein tracks mirror RNA selection and use validated residue coordinates."""

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.patches import Polygon, Rectangle

import allos as al
from allos.pl._scale import _scale

BIN1 = ["ENSMUST00000234496.1", "ENSMUST00000234857.1"]


def _check(fig):
    fig.canvas.draw()
    rna, aa = fig.axes
    assert aa.get_ylim() == rna.get_ylim()
    assert aa.bbox.y0 == pytest.approx(rna.bbox.y0)
    assert aa.bbox.y1 == pytest.approx(rna.bbox.y1)
    return [text.get_text() for text in aa.texts]


def test_domains_on_shared_residue_scale():
    x = al.datasets.mouse_cortex(annotate=True)
    ref = al.ProteinAnnotations.example("Bin1")
    al.pp.annotate_proteins(x, ref, taxon_id=10090)
    fig = al.pl.proteins(x, "Bin1", transcripts=BIN1, include_candidates=True)
    try:
        labels = _check(fig)
        assert any("candidates" in s for s in labels)
        assert {"410 aa", "434 aa"} <= set(labels)
        aa = fig.axes[1]
        assert aa.get_xlim() == (0, 434)
        intervals = [(p.get_x(), p.get_width()) for p in aa.patches if p.get_hatch()]
        assert intervals == [(18, 215), (343, 64), (18, 215), (367, 64)]
    finally:
        plt.close(fig)


def test_candidates_are_opt_in_and_review_is_respected():
    x = al.datasets.mouse_cortex(annotate=True)
    ref = al.ProteinAnnotations.example("Myl6")
    first = ref.annotations.index[0]
    ref.review_feature(first, decision="accepted", actor="test", reason="Checked against sequence")
    al.pp.annotate_proteins(x, ref, taxon_id=10090)
    fig = al.pl.proteins(x, "Myl6")
    try:
        labels = _check(fig)
        assert sum("143–150" in s for s in labels) == 1
        assert not any(p.get_hatch() for p in fig.axes[1].patches)
    finally:
        plt.close(fig)


def test_counts_determine_order_and_missing_cds_is_retained():
    x = al.datasets.mouse_cortex(annotate=True)
    x.X.data.fill(0)
    ids = al.get.isoform_usage(x, "Bin1", "cell_type", top_n=4).transcript_id.unique()
    fig = al.pl.proteins(x, "Bin1", "cell_type", top_n=4)
    try:
        labels = _check(fig)
        assert "No annotated CDS" in labels
        assert [t.get_text() for t in fig.axes[0].texts if t.get_text() in x.var_names] == list(ids)
    finally:
        plt.close(fig)


def test_invalid_options_leave_no_open_figures():
    x = al.datasets.mouse_cortex(annotate=True)
    before = plt.get_fignums()
    with pytest.raises(ValueError, match="figsize"):
        al.pl.proteins(x, "Pkm", figsize=(3, 2))
    with pytest.raises(ValueError, match="highlight"):
        al.pl.proteins(x, "Pkm", highlight="unknown")
    with pytest.raises(ValueError, match="layout"):
        al.pl.proteins(x, "Pkm", layout="invalid")
    assert before == plt.get_fignums()


@pytest.mark.parametrize(
    ("gene", "ids", "lengths", "scale"),
    [
        ("Bin1", BIN1, [410, 434], "auto"),
        ("Myl6", ["ENSMUST00000164181.1", "ENSMUST00000218127.1"], [151, 151], 0.3),
    ],
)
def test_linked_ribbons_match_spliced_coding_path(gene, ids, lengths, scale):
    x = al.datasets.mouse_cortex(annotate=True)
    td = al.get.transcripts(x, gene=gene)
    axis = _scale({tid: td.arrays(tid) for tid in ids}, intron_scale=scale)
    fig = al.pl.proteins(x, gene, transcripts=ids, layout="linked", intron_scale=scale)
    try:
        fig.canvas.draw()
        (ax,) = fig.axes
        ribbons = [p.get_xy()[:4] for p in ax.patches if isinstance(p, Polygon)]
        levels = sorted({xy[0, 1] for xy in ribbons}, reverse=not ax.yaxis_inverted())
        for tid, length, y in zip(ids, lengths, levels, strict=True):
            actual = sorted(tuple(xy[:, 0]) for xy in ribbons if xy[0, 1] == y)
            blocks = td.protein_to_genome(tid, 1, length)
            edges = np.cumsum([0, *(hi - lo for lo, hi in blocks)]) / (3 * max(lengths))
            if td.get_strand(tid) == -1:
                edges = 1 - edges
                # Myl6 codon 143 spans a splice junction after its first base.
                assert edges[-2] == pytest.approx(26 / 453)
            expected = []
            for block, a, b in zip(blocks, edges[:-1], edges[1:], strict=True):
                expected.append((*np.interp(block, *axis), max(a, b), min(a, b)))
            np.testing.assert_allclose(actual, sorted(expected), atol=1e-10)
    finally:
        plt.close(fig)


@pytest.mark.parametrize("show", [False, True])
def test_linked_keeps_noncoding_rows_and_hides_candidates_by_default(show):
    x = al.datasets.mouse_cortex(annotate=True)
    al.pp.annotate_proteins(x, al.ProteinAnnotations.example("Bin1"), taxon_id=10090)
    ids = [*BIN1, "ENSMUST00000234373.1"]
    options = {"include_candidates": True} if show else {}
    fig = al.pl.proteins(x, "Bin1", transcripts=ids, layout="linked", **options)
    try:
        fig.canvas.draw()
        (ax,) = fig.axes
        labels = " ".join(t.get_text() for t in ax.texts)
        assert ids[-1] in labels and "No annotated CDS" in labels
        assert ("SH3_9" in labels) is show
        rectangles = [p for p in ax.patches if isinstance(p, Rectangle)]
        assert any(p.get_linestyle() != "solid" for p in rectangles) is show
    finally:
        plt.close(fig)


def test_linked_comparison_brackets_follow_reverse_residue_coordinates():
    x = al.datasets.mouse_cortex(annotate=True)
    ref = al.ProteinAnnotations.example("Myl6")
    al.pp.annotate_proteins(x, ref, taxon_id=10090)
    fig = al.pl.proteins(x, "Myl6", layout="linked", include_candidates=True)
    try:
        (ax,) = fig.axes
        assert [t.get_text() for t in ax.texts].count("143–150") == 2
        brackets = [line.get_xdata() for line in ax.lines if len(line.get_xdata()) == 4]
        np.testing.assert_allclose(brackets, np.array([[1, 1, 9, 9]] * 2) / 151)
        assert not any(t.get_text() == "Variable residues" for t in ax.texts)
    finally:
        plt.close(fig)
