"""Structural attribution of complete SwitchSearch profiles."""

import numpy as np
import pandas as pd
import pytest

import allos as al


def _example(counts, **kwargs):
    obs = pd.DataFrame({"group": ["A", "B"]}, index=["a", "b"])
    columns = [f"t{i}" for i in range(len(counts[0]))]
    var = pd.DataFrame({"gene_symbol": "G", "gene_id": "id1"}, index=columns)
    data = al.io.from_counts(np.asarray(counts), obs=obs, var=var)
    results = al.tl.switch_search(data, "group", method="pooled", level="transcript", **kwargs)
    return data, results


def _annotation(tmp_path):
    gtf = tmp_path / "exons.gtf"
    gtf.write_text(
        "".join(
            f'1\t.\texon\t{p}\t{p + 9}\t.\t+\t.\ttranscript_id "{tid}"; '
            'gene_id "id1"; gene_name "G";\n'
            for tid, starts in [
                ("t0", [1, 21, 41, 61, 81]),
                ("t1", [1, 41, 81]),
                ("t2", [1, 41, 81]),
            ]
            for p in starts
        )
    )
    return al.io.read_gtf(gtf)


def test_one_pair_multiple_events_preserves_direction_and_mass(tmp_path):
    data, tx = _example([[90, 10], [10, 90]])
    td = _annotation(tmp_path)
    before = tx.copy()
    expected = al.get.switch_events(data, tx, transcript_data=td)
    assert not data.varm
    al.pp.annotate_transcripts(data, td)
    table = data.varm["allos_transcripts"].copy()
    out = al.get.switch_events(data, tx)
    pd.testing.assert_frame_equal(out, expected)
    pd.testing.assert_frame_equal(tx, before)
    pd.testing.assert_frame_equal(table, data.varm["allos_transcripts"])
    np.testing.assert_array_equal(data.layers["counts"].toarray(), [[90, 10], [10, 90]])
    assert len(out) == out.event_id.nunique() == 2
    assert out.gene_id.eq("id1").all() and out.gene_symbol.eq("G").all()
    assert out.gained_transcript.eq("t1").all() and out.lost_transcript.eq("t0").all()
    assert out.transcript_a.equals(out.gained_transcript)
    assert out.transcript_b.equals(out.lost_transcript)
    assert out.source_gene_fdr.eq(tx.p_value_adj.iloc[0]).all()
    assert not {"p_value", "p_value_adj", "transcript_p_value"}.intersection(out)
    np.testing.assert_allclose(out.pair_mass, 0.8)
    np.testing.assert_allclose(out.event_weight, 0.4)
    assert out.unassigned_weight.sum() == 0
    assert al.get.switch_events(data, tx, min_delta=0.81).empty


def test_proportional_pairing_threshold_identical_and_missing_models(tmp_path):
    data, tx = _example([[550, 300, 100, 50], [150, 205, 590, 55]], min_counts=110)
    assert tx.loc[~tx.tested, "transcript_id"].tolist() == ["t3"]
    td = _annotation(tmp_path)
    out = al.get.switch_events(data, tx, transcript_data=td)
    assert set(out.status) == {"classified", "identical_paths", "below_threshold"}
    assert out.event_weight.sum() == pytest.approx(0.49 * 0.4 / 0.495)
    assert out[out.status == "identical_paths"].unassigned_weight.sum() == pytest.approx(
        0.49 * 0.095 / 0.495
    )
    tail = out[out.event_type == "REMAINDER"]
    assert tail.unassigned_weight.item() == pytest.approx(0.005)
    assert tail.gained_transcript.isna().all()
    assert out.event_weight.sum() + out.unassigned_weight.sum() == pytest.approx(0.495)
    full = al.get.switch_events(data, tx, transcript_data=td, min_delta_psi=0.005)
    missing = full[full.status == "missing_model"]
    assert missing.gained_transcript.eq("t3").all()
    assert missing.unassigned_weight.sum() == pytest.approx(0.005)
    assert missing.event_type.eq("UNRESOLVED").all()
    assert "REMAINDER" not in set(full.event_type)
    assert al.get.switch_events(
        data, tx, min_delta_psi=1
    ).unassigned_weight.item() == pytest.approx(0.495)


def test_all_unresolved_without_models_and_total_shift_can_exceed_delta_pi():
    data, _ = _example([[25, 25, 25, 5, 10, 10], [5, 10, 10, 25, 25, 25]])
    del data.var["gene_id"]
    tx = al.tl.switch_search(data, "group", method="pooled", level="transcript")
    out = al.get.switch_events(data, tx)
    assert "gene_id" not in out
    assert len(out) == 9 and out.status.eq("missing_model").all()
    assert out.event_weight.sum() == 0
    assert out.unassigned_weight.sum() == pytest.approx(0.5)
    np.testing.assert_allclose(out.total_shift, 0.5)
    np.testing.assert_allclose(out.delta_pi, 0.35)


def test_shared_symbol_keeps_distinct_gene_ids():
    data, _ = _example([[90, 10, 10, 90], [10, 90, 90, 10]])
    data.var["gene_id"] = ["id1", "id1", "id2", "id2"]
    tx = al.tl.switch_search(data, "group", method="pooled", level="transcript")
    pairs = al.get.switch_events(data, tx).set_index("gene_id")
    assert pairs.gained_transcript.to_dict() == {"id1": "t1", "id2": "t2"}
    assert pairs.lost_transcript.to_dict() == {"id1": "t0", "id2": "t3"}


def test_dont_infer_pairs_from_gene_results_or_incomplete_rows():
    data, tx = _example([[90, 10, 0], [10, 90, 0]])
    with pytest.raises(ValueError, match="level='transcript'"):
        al.get.switch_events(data, al.tl.switch_search(data, "group", method="pooled"))
    with pytest.raises(ValueError, match="one row"):
        al.get.switch_events(data, pd.concat([tx, tx]))
    for missing in ("t0", "t2"):
        with pytest.raises(ValueError, match="complete transcript"):
            al.get.switch_events(data, tx[tx.transcript_id != missing])
    with pytest.raises(ValueError, match="gene_id"):
        al.get.switch_events(data, tx.assign(gene_id="other"))
    with pytest.raises(ValueError, match="transcript|Transcript"):
        al.get.switch_events(data, tx.replace({"transcript_id": {"t2": "unknown"}}))
    for value in (True, -0.1, 1.1, np.nan):
        with pytest.raises(ValueError, match="min_delta_psi"):
            al.get.switch_events(data, tx, min_delta_psi=value)
    empty = al.get.switch_events(data, tx.iloc[:0])
    assert empty.empty and {"gene_symbol", "event_type", "event_weight"}.issubset(empty)


def test_pseudobulk_uses_mean_replicate_psi_with_a_pooled_option():
    pytest.importorskip("edgepython")
    cells = al.datasets.mouse_cortex(annotate=True)
    tx = al.tl.switch_search(
        cells,
        "cell_class",
        method="pseudobulk",
        groups=["Neuron", "Glia"],
        level="transcript",
        replicate="sample",
        paired=True,
    )
    tx = tx[tx.gene_symbol == "Myl6"]
    before = tx.copy()
    for mode, prefix in [("auto", "replicate_"), ("pooled", "")]:
        out = al.get.switch_events(cells, tx, effect=mode, fdr=1, min_delta=0)
        expected = tx[prefix + "delta_psi"].abs().sum() / 2
        assert out.event_weight.sum() + out.unassigned_weight.sum() == pytest.approx(expected)
        np.testing.assert_allclose(out.delta_pi, tx[prefix + "delta_pi"].iloc[0])
        assert out.source_gene_fdr.eq(tx.p_value_adj.iloc[0]).all()
    pd.testing.assert_frame_equal(tx, before)
