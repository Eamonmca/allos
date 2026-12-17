"""Protein tracks mirror RNA selection and use validated residue coordinates."""

import matplotlib.pyplot as plt
import pytest

import allos as al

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
    assert before == plt.get_fignums()
