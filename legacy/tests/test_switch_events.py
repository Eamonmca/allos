"""Structural cases adapted from the allos_next reference suite."""

import numpy as np
import pandas as pd
import pytest
import anndata as ad
from allos.transcript_data import TranscriptData
from allos.switch_search import SwitchSearch
from allos.diu_events import classify_transcript_pair, interpret_switches
from matplotlib import pyplot as plt


def write_gtf(path, models, strand="+"):
    with path.open("w") as f:
        for tid, gid, exons in models:
            attrs = f'gene_id "{gid}"; gene_name "{gid}"; transcript_id "{tid}"; transcript_name "{tid}";'
            f.write(f"chr1\ttest\ttranscript\t{exons[0][0] + 1}\t{exons[-1][1]}\t.\t{strand}\t.\t{attrs}\n")
            for s, e in exons:
                f.write(f"chr1\ttest\texon\t{s + 1}\t{e}\t.\t{strand}\t.\t{attrs}\n")


CASES = [
    ("SE", [(100, 120), (150, 170), (200, 220)], [(100, 120), (200, 220)]),
    ("RI", [(100, 220)], [(100, 120), (200, 220)]),
    ("A5SS", [(100, 120), (200, 220)], [(100, 130), (200, 220)]),
    ("A3SS", [(100, 120), (200, 220)], [(100, 120), (190, 220)]),
    ("MXE", [(100, 120), (150, 170), (250, 270)], [(100, 120), (200, 220), (250, 270)]),
    ("AFE", [(100, 120), (250, 270)], [(200, 220), (250, 270)]),
    ("ALE", [(100, 120), (150, 170)], [(100, 120), (200, 220)]),
    ("TSS", [(100, 120), (200, 220)], [(110, 120), (200, 220)]),
    ("TES", [(100, 120), (200, 220)], [(100, 120), (200, 210)]),
]


@pytest.mark.parametrize("strand", ["+", "-"])
@pytest.mark.parametrize("kind,a,b", CASES)
def test_event_topology_coordinates_and_order(tmp_path, strand, kind, a, b):
    path = tmp_path / "events.gtf"
    write_gtf(path, [("a", "g", a), ("b", "g", b)], strand)
    swap = {"A5SS": "A3SS", "A3SS": "A5SS", "AFE": "ALE", "ALE": "AFE", "TSS": "TES", "TES": "TSS"}
    td = TranscriptData(str(path))
    r = classify_transcript_pair(td, "a", "b")
    reverse = classify_transcript_pair(td, "b", "a")
    assert r.event_type.tolist() == [swap.get(kind, kind) if strand == "-" else kind]
    assert r.event_id.tolist() == reverse.event_id.tolist()
    assert r.iloc[0].junctions_a == reverse.iloc[0].junctions_b
    if kind == "SE":
        assert r.iloc[0].regions == [[150, 170]]
    if kind == "RI":
        assert r.iloc[0].regions == [[120, 200]]
    if kind == "A5SS":
        assert r.iloc[0].regions == [[120, 130]]
    assert classify_transcript_pair(td, "a", "a").empty


def case(tmp_path):
    path = tmp_path / "events.gtf"
    write_gtf(
        path,
        [
            ("a", "g", [(100, 120), (150, 170), (200, 220)]),
            ("b", "g", [(100, 120), (200, 220)]),
            ("c", "g", [(100, 120), (200, 210)]),
        ],
    )
    td = TranscriptData(str(path))
    x = ad.AnnData(
        np.array([[80, 10, 10], [40, 40, 20]]),
        obs=pd.DataFrame({"cell_type": ["A", "B"]}, index=["x", "y"]),
        var=pd.DataFrame({"geneId": ["g"] * 3}, index=["a", "b", "c"]),
    )
    return td, SwitchSearch(x)


def test_preserve_shift_across_pairs_events_and_contrasts(tmp_path):
    td, ss = case(tmp_path)
    tx = ss.find_switches_chi2(min_reads=1, return_all=True, output_level="transcript")
    result = interpret_switches(td, tx)
    assert result.pairs.pair_mass.tolist() == pytest.approx([0.3, 0.1])
    assert set(result.pairs.gained_transcript) == {"b", "c"}
    assert result.events.event_weight.sum() == pytest.approx(0.4)
    assert result.classes.set_index("event_type").shift_sum.to_dict() == pytest.approx(
        {"SE": 0.35, "TES": 0.05}
    )
    assert result.classes.fraction.sum() == pytest.approx(1)
    assert result.switches.dominant_event.tolist() == ["SE"]
    assert result.events.source_gene_fdr.eq(tx.adj_pval.iloc[0]).all()
    assert not result.events.is_event_level_test.any()
    assert (result.for_gene("g").read_support == "not_assessed").all()
    assert result.classes.set_index("event_type").loc["SE", "n_genes"] == 1
    assert result.classes.set_index("event_type").loc["SE", "n_events"] == 1
    rev = ss.find_switches_chi2(
        min_reads=1, return_all=True, output_level="transcript", comparisons=[("B", "A")]
    )
    other = interpret_switches(td, rev)
    assert other.pairs.gained_transcript.eq("a").all()
    assert set(result.events.event_id) == set(other.events.event_id)
    for metric in ("fraction", "n_genes", "shift_sum", "median_shift", "n_events"):
        f, _, _ = result.plot(metric=metric)
        f.canvas.draw()
        plt.close(f)


def test_annotation_failures_and_below_threshold_are_explicit(tmp_path):
    td, ss = case(tmp_path)
    tx = ss.find_switches_chi2(min_reads=1, return_all=True, output_level="transcript")
    tx.loc[tx.transcript_id == "b", "transcript_id"] = "missing"
    result = interpret_switches(td, tx, min_delta_psi=0.15)
    assert set(result.events.classification_status) == {"missing_transcript", "below_threshold"}
    assert result.events.unassigned_weight.sum() == pytest.approx(0.4)
    assert result.events.event_weight.sum() == 0
    assert result.events.diagnostic.notna().all()
    assert result.classes.fraction.sum() == pytest.approx(1)
    with pytest.raises(ValueError, match="all transcripts"):
        interpret_switches(td, tx.iloc[:2])
    with pytest.raises(ValueError, match="Duplicate"):
        interpret_switches(td, pd.concat([tx, tx]))
    empty = interpret_switches(td, tx, min_delta_pi=0.9)
    assert empty.events.empty and empty.switches.empty and empty.classes.empty
    with pytest.raises(ValueError, match="No matching"):
        empty.plot()


def test_leading_pair_from_gene_results_and_no_false_exact_end_claim(tmp_path):
    td, ss = case(tmp_path)
    gene = ss.find_switches_chi2(min_reads=1)
    result = interpret_switches(td, gene)
    assert result.events.pairing.tolist() == ["leading_pair"]
    assert result.events.event_type.tolist() == ["SE"]
    assert result.events.event_weight.iloc[0] == pytest.approx(0.3)
    assert set(classify_transcript_pair(td, "a", "c").event_scope) == {
        "internal_splicing",
        "terminal_boundary",
    }


def test_rank_class_and_validate_comparable_scales(tmp_path):
    td, s = case(tmp_path)
    tx = s.find_switches_chi2(min_reads=1, return_all=True, output_level="transcript")
    result = interpret_switches(td, tx)
    assert result.for_class("SE").allocated_shift.iloc[0] == pytest.approx(0.35)
    assert result.for_class("RI").empty
    fig, ax, m = result.plot(event_order=["RI", "SE", "TES"], vmax=100)
    assert m.index.tolist() == ["RI", "SE", "TES"]
    assert m.iloc[0, 0] == 0.0
    plt.close(fig)
    with pytest.raises(ValueError, match="event_order"):
        result.plot(event_order=["SE"])
    unknown = interpret_switches(td, tx.assign(gene_id="other"))
    assert set(unknown.events.classification_status) == {"gene_mismatch"}
