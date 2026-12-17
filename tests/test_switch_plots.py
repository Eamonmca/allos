"""A figure is a view of one family of tests, including non-hits and missing pairs."""

from io import BytesIO

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

import allos as al


@pytest.fixture
def cells():
    obs = pd.DataFrame({"group": ["A", "B", "C", "D"]}, index=list("abcd"))
    var = pd.DataFrame(
        {"gene_symbol": ["Clta", "Clta", "Myl6", "Myl6"]}, index=["t1", "t2", "t3", "t4"]
    )
    counts = [[10, 90, 80, 20], [90, 10, 57, 43], [10, 90, 80, 20], [0, 0, 0, 0]]
    return al.io.from_counts(np.array(counts), obs=obs, var=var)


@pytest.fixture
def tx(cells):
    return al.tl.switch_search(cells, "group", method="pooled", level="transcript")


def check_svg(fig):
    buf = BytesIO()
    try:
        fig.savefig(buf, format="svg", bbox_inches="tight")
        assert b"<svg" in buf.getvalue()
    finally:
        plt.close(fig)


def test_matrix_from_either_level(cells, tx):
    source = tx.copy()
    genes = al.tl.switch_search(cells, "group", method="pooled")
    hits = al.get.switch_matrix(tx)
    pd.testing.assert_frame_equal(hits, al.get.switch_matrix(genes))
    assert hits.index.tolist() == list("ABCD")
    assert hits.loc["A", "B"] == hits.loc["B", "A"] == 2
    assert hits.loc["A", "C"] == 0 and hits["D"].isna().all()
    assert al.get.switch_matrix(tx, stat="leaders").loc["A", "B"] == 1
    assert al.get.switch_matrix(tx, stat="tested").loc["A", "B"] == 2
    assert al.get.switch_matrix(tx, stat="fraction", min_delta=0.5).loc["A", "B"] == 0.5
    fig = al.pl.switch_matrix({"All": genes, "Again": tx}, labels={"A": "Alpha"})
    assert len(fig.axes) == 3
    ax = fig.axes[0]
    assert len(ax.patches) == 6 and all(p.get_edgecolor()[:3] == (1, 1, 1) for p in ax.patches)
    assert "–" in [s.get_text() for s in ax.texts]
    assert ax.get_xticklabels()[0].get_text() == "Alpha"
    check_svg(fig)
    pd.testing.assert_frame_equal(tx, source)


def test_original_bh_kept_and_gene_ids_disambiguate_symbols(tx):
    tx["gene_id"] = tx.gene_symbol
    tx["gene_symbol"] = "Same"
    tx["p_value_adj"] = np.where(tx.gene_id.eq("Clta"), 0.05, 0.051)
    tx["p_value"] = 0.001
    assert al.get.switch_matrix(tx).loc["A", "B"] == 1
    tx.attrs.clear()
    tx["group_1"] = tx.group_1.map({"A": 1, "B": 2})
    tx["group_2"] = tx.group_2.map({"B": 2, "C": 3})
    assert al.get.switch_matrix(tx, groups=[3, 2, 1]).loc[1, 2] == 1
    check_svg(al.pl.switch_volcano(tx, pairs=(1, 2)))


def test_signed_volcano_and_effects_are_ordered_and_deterministic(tx):
    tx = tx.iloc[::-1].copy()
    tx.loc[tx.gene_symbol.eq("Clta"), "p_value_adj"] = 0
    source = tx.copy()
    fig = al.pl.switch_volcano(tx, pairs=[("A", "B"), ("A", "D")], signed=True, max_log=5)
    points = np.vstack([c.get_offsets() for c in fig.axes[0].collections])
    np.testing.assert_allclose(sorted(points[:, 0]), [-80, 23])
    assert np.isfinite(points).all() and points[:, 1].max() == 5
    assert any("No eligible" in t.get_text() for t in fig.axes[1].texts)
    check_svg(fig)
    fig = al.pl.switch_effects(tx, pair=("A", "B"), genes="Clta", top_n=None)
    assert {"t1", "−80.0", "Clta"} <= {t.get_text() for t in fig.axes[0].texts}
    check_svg(fig)
    pd.testing.assert_frame_equal(source, tx)


def test_replicate_weighting_moves_both_thresholds_and_endpoints(tx):
    tx = tx[tx.group_1.eq("A") & tx.group_2.eq("B")].copy()
    tx["method"] = "pseudobulk"
    tx["replicate_delta_pi"] = 0.04
    tx["replicate_dominance_switch"] = False
    tx["replicate_psi_1"] = np.where(tx.transcript_id.isin(["t1", "t3"]), 0.9, 0.1)
    tx["replicate_psi_2"] = np.where(tx.transcript_id.isin(["t1", "t3"]), 0.86, 0.14)
    tx["replicate_delta_psi"] = tx.replicate_psi_1 - tx.replicate_psi_2
    assert al.get.switch_matrix(tx).loc["A", "B"] == 0
    assert al.get.switch_matrix(tx, effect="pooled").loc["A", "B"] == 2
    fig = al.pl.switch_effects(tx, pair=("A", "B"))
    assert "+4.0" in {t.get_text() for t in fig.axes[0].texts}
    check_svg(fig)


def test_concordance_matches_full_panels_and_transcript_ids(tx):
    other = tx.iloc[::-1].copy()
    other.loc[other.transcript_id.eq("t2"), "transcript_id"] = "novel"
    fig = al.pl.switch_concordance(tx, other, pair=("A", "B"))
    ax = fig.axes[0]
    assert "1 matched gene   ·   1 excluded" in {t.get_text() for t in ax.texts}
    coords = np.vstack([c.get_offsets() for c in ax.collections])
    np.testing.assert_allclose(coords, [[23, 23]])
    check_svg(fig)
    with pytest.raises(ValueError, match="gene_id"):
        al.pl.switch_concordance(tx, tx.assign(gene_id=tx.gene_symbol), pair=("A", "B"))
    with pytest.raises(ValueError, match="jointly tested"):
        al.pl.switch_concordance(tx, tx.assign(tested=False), pair=("A", "B"))


def test_empty_results_and_similarity(cells):
    empty = al.tl.switch_search(cells, "group", method="pooled", min_counts=1000)
    assert al.get.switch_matrix(empty).isna().all().all()
    check_svg(al.pl.switch_volcano(empty))
    check_svg(al.pl.switch_matrix(empty))
    check_svg(al.pl.isoform_similarity(cells, "group", labels={"A": "Alpha"}))


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(fdr=0),
        dict(fdr=np.nan),
        dict(min_delta=1.1),
        dict(stat="any"),
        dict(effect="replicate"),
        dict(groups=["A", "A"]),
        dict(groups="AB"),
    ],
)
def test_bad_options_raise(tx, kwargs):
    with pytest.raises(ValueError):
        al.get.switch_matrix(tx, **kwargs)


def test_invalid_inputs_fail_clearly(tx):
    for frame in [
        tx.assign(p_value_adj=-1),
        tx.assign(delta_pi=np.nan),
        tx.assign(dominance_switch="False"),
        tx.assign(section=tx.group_1),
        tx.assign(method=np.where(tx.tested & tx.transcript_id.eq("t1"), "pseudobulk", "pooled")),
        tx.assign(p_value_adj=np.linspace(0, 1, len(tx))),
    ]:
        with pytest.raises(ValueError):
            al.get.switch_matrix(frame)
    with pytest.raises(ValueError, match="complete"):
        al.pl.switch_effects(tx.iloc[1:], pair=("A", "B"))
    with pytest.raises(ValueError, match="level"):
        al.pl.switch_volcano(
            tx.drop(columns="transcript_id").drop_duplicates(["group_1", "group_2", "gene_symbol"]),
            signed=True,
        )
    with pytest.raises(ValueError, match="ordered"):
        al.pl.switch_volcano(tx, pairs=("B", "A"))
    with pytest.raises(ValueError, match="one ordered"):
        al.pl.switch_effects(tx)
    with pytest.raises(ValueError, match="genes"):
        al.pl.switch_effects(tx, pair=("A", "B"), genes=["Missing"])
    with pytest.raises(ValueError, match="top_n"):
        al.pl.switch_effects(tx, pair=("A", "B"), top_n=0)
