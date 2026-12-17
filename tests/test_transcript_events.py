"""Exon-path differences must agree with the selected transcript models."""

import numpy as np
import pandas as pd
import pytest

import allos as al
from allos._events import compare

SKIP = [(10, 20), (60, 70)]
INCLUDE = [(10, 20), (30, 40), (60, 70)]
MYL6 = ["ENSMUST00000164181.1", "ENSMUST00000218127.1"]
PKM = ["ENSMUST00000034834.15", "ENSMUST00000163694.3"]


def model(exons, strand=1):
    return {
        "chrom": "1",
        "strand": strand,
        "exons": np.array(exons),
        "junctions": np.array(
            [(a[1], b[0]) for a, b in zip(exons, exons[1:], strict=False)]
        ).reshape(-1, 2),
    }


@pytest.mark.parametrize(
    "a,b,plus,minus,regions",
    [
        (SKIP, INCLUDE, "SE", "SE", ((30, 40),)),
        (SKIP, [(10, 70)], "RI", "RI", ((20, 60),)),
        (SKIP, [(10, 25), (60, 70)], "A5SS", "A3SS", ((20, 25),)),
        (SKIP, [(10, 20), (55, 70)], "A3SS", "A5SS", ((55, 60),)),
        (INCLUDE, [(10, 20), (44, 49), (60, 70)], "MXE", "MXE", ((30, 40), (44, 49))),
        # A partial overlap is not MXE. Only the two overhangs change membership.
        (INCLUDE, [(10, 20), (35, 45), (60, 70)], "COMPLEX", "COMPLEX", ((30, 35), (40, 45))),
        # An acceptor at the other transcript's donor must stay a distinct node.
        (INCLUDE, [(10, 20), (40, 45), (60, 70)], "MXE", "MXE", ((30, 40), (40, 45))),
        (SKIP, [(30, 40), (60, 70)], "AFE", "ALE", ((10, 20), (30, 40))),
        (SKIP, [(10, 20), (40, 50)], "ALE", "AFE", ((40, 50), (60, 70))),
        (SKIP, [(12, 20), (60, 70)], "TSS", "TES", ((10, 12),)),
        (SKIP, [(10, 20), (60, 69)], "TES", "TSS", ((69, 70),)),
        (
            SKIP,
            [(10, 20), (30, 35), (45, 50), (60, 70)],
            "COMPLEX",
            "COMPLEX",
            ((30, 35), (45, 50)),
        ),
    ],
)
def test_local_event_on_both_strands(a, b, plus, minus, regions):
    for strand, expected in [(1, plus), (-1, minus)]:
        rows = compare({"a": model(a, strand), "b": model(b, strand)})
        assert rows.event_type.tolist() == [expected]
        assert rows.iloc[0].regions == regions
        assert rows.iloc[0].chrom == "1"
        assert rows.iloc[0].strand == ("+" if strand == 1 else "-")


def test_reversing_pair_preserves_identity_and_exchanges_junctions():
    a, b = model(SKIP), model(INCLUDE)
    forward = compare({"a": a, "b": b}).iloc[0]
    reverse = compare({"b": b, "a": a}).iloc[0]
    assert forward.event_id == reverse.event_id
    assert forward.transcript_a == reverse.transcript_b == "a"
    assert (forward.start, forward.end) == (20, 60)
    assert forward.junctions_a == reverse.junctions_b == ((20, 60),)
    assert forward.junctions_b == reverse.junctions_a == ((20, 30), (40, 60))
    np.testing.assert_array_equal(a["exons"], SKIP)
    np.testing.assert_array_equal(b["exons"], INCLUDE)


@pytest.mark.parametrize(
    "other",
    [model(SKIP, -1), model(SKIP) | {"chrom": "2"}, model([(10, 30), (25, 45)])],
)
def test_incompatible_models_are_rejected(other):
    with pytest.raises(ValueError):
        compare({"a": model(SKIP), "b": other})


def test_coding_changes_alone_do_not_create_splicing_events():
    a, b = model(SKIP), model(SKIP)
    a["cds"] = np.array([[12, 20], [60, 64]])
    b["cds"] = np.array([[15, 20], [60, 67]])
    events = compare({"a": a, "b": b})
    assert events.empty
    assert {"event_id", "event_type", "regions", "junctions_a", "junctions_b"} <= set(events)


def test_bundled_models_separate_internal_and_terminal_changes():
    td = al.io.read_gtf(al.datasets.mouse_gtf())
    events = al.get.transcript_events(td, "Myl6", transcripts=MYL6)
    assert events.event_id.is_unique
    assert events.set_index("event_type").regions.to_dict() == {
        "SE": ((128491719, 128491764),),
        "TSS": ((128493857, 128493875),),
        "TES": ((128490859, 128490860),),
    }
    by_id = al.get.transcript_events(td, "ENSMUSG00000090841", transcripts=MYL6)
    pd.testing.assert_frame_equal(events, by_id)


def test_compare_every_pair_without_truncating_the_explicit_selection():
    data = al.datasets.mouse_e18("s951", annotate=True)
    ids = PKM + ["ENSMUST00000215660.1"]
    explicit = al.get.transcript_events(data, "Pkm", transcripts=ids)
    all_pairs = al.get.transcript_events(data, "Pkm", top_n=None)
    expected = {(ids[0], ids[1]), (ids[0], ids[2]), (ids[1], ids[2])}
    assert set(zip(explicit.transcript_a, explicit.transcript_b, strict=True)) == expected
    assert sorted(explicit.event_id) == sorted(all_pairs.event_id)
    with pytest.raises(ValueError, match="at least two"):
        al.get.transcript_events(data, "Pkm", top_n=1)


def test_attached_and_external_models_agree_without_mutating_counts():
    data = al.datasets.mouse_e18("s951", annotate=True)
    before = data.copy()
    attached = al.get.transcript_events(data, "Pkm", transcripts=PKM)
    td = al.io.read_gtf(al.datasets.mouse_gtf())
    raw = al.datasets.mouse_e18("s951")
    external = al.get.transcript_events(raw, "Pkm", transcripts=PKM, transcript_data=td)
    assert set(attached.event_type) == {"MXE", "TSS", "TES"}
    pd.testing.assert_frame_equal(attached, external)
    assert "allos_transcripts" not in raw.varm
    pd.testing.assert_frame_equal(data.varm["allos_transcripts"], before.varm["allos_transcripts"])
    assert (data.X != before.X).nnz == (data.layers["counts"] != before.layers["counts"]).nnz == 0


def test_missing_selected_model_never_substitutes_another_transcript():
    data = al.datasets.mouse_e18("s951")
    with pytest.raises(ValueError):
        al.get.transcript_events(data, "Pkm", transcripts=PKM)
    td = al.io.read_gtf(al.datasets.mouse_gtf())
    with pytest.raises(ValueError):
        al.get.transcript_events(
            data, "Pkm", transcript_data=td, transcripts=[PKM[0], "ENSMUST00000215660.1"]
        )


def test_group_and_layer_selection_use_the_same_ranking_as_usage():
    data = al.datasets.mouse_e18("s951", annotate=True)
    # Keep the original models but make the preferred pair depend on the selected group.
    data = data[:, data.var.gene_symbol.eq("Pkm")].copy()
    data.obs["group"] = ["A"] + ["B"] * (data.n_obs - 1)
    values = np.zeros(data.shape, dtype=int)
    values[0] = [8, 2, 0]
    values[1] = [0, 3, 7]
    data.layers["custom"] = values
    for group in ["A", "B"]:
        kwargs = dict(groups=[group], layer="custom")
        selected = al.get.isoform_usage(data, "Pkm", "group", top_n=2, **kwargs)
        events = al.get.transcript_events(data, "Pkm", "group", **kwargs)
        assert set(events.transcript_a) | set(events.transcript_b) == set(selected.transcript_id)
