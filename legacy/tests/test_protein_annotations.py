"""Portable, versioned protein annotations and the bundled mouse examples."""

from io import BytesIO
from itertools import combinations
import json
from xml.etree import ElementTree

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pytest

from allos.protein_annotations import ProteinAnnotations, protein_examples
from allos.protein_plots import plot_protein_example
from allos.atlas_plots import protein_track_features


@pytest.mark.parametrize("gene", protein_examples())
def test_mouse_examples_are_self_contained_and_legible(gene, tmp_path):
    store = ProteinAnnotations.example(gene)
    assert store.annotation_records()
    assert all(f["source"]["uri"].startswith("https://") for f in store.annotation_records())
    assert all(not rec["annotations"] for rec in store.records().values())
    path = store.save(tmp_path / "annotations.json")
    assert ProteinAnnotations.load(path).dumps() == store.dumps()
    with pytest.raises(FileExistsError):
        store.save(path)
    for mode, candidates in [("auto", True), ("key", True), ("none", False)]:
        fig = plot_protein_example(gene, label_mode=mode, show_candidates=candidates)
        try:
            fig.set_dpi(150)
            fig.canvas.draw()
            texts = fig.texts + [t for ax in fig.axes for t in ax.texts]
            boxes = [t.get_window_extent(fig.canvas.get_renderer()) for t in texts]
            assert all(0 <= b.x0 <= b.x1 <= fig.bbox.x1 and 0 <= b.y0 <= b.y1 <= fig.bbox.y1 for b in boxes)
            assert not any(a.overlaps(b) for a, b in combinations(boxes, 2))
            marks = [
                line for ax in fig.axes for line in ax.lines if (line.get_gid() or "").startswith("evidence-")
            ]
            assert len(marks) == (len(store.annotation_records()) if candidates else 0)
            if mode == "none":
                assert not any("-label-" in (t.get_gid() or "") for t in texts)
            if mode == "auto":
                svg = BytesIO()
                fig.savefig(svg, format="svg")
                xml = svg.getvalue()
                ids = [e.attrib["id"] for e in ElementTree.fromstring(xml).iter() if "id" in e.attrib]
                assert len(ids) == len(set(ids)) and b"<image" not in xml
        finally:
            plt.close(fig)


@pytest.mark.parametrize("gene", protein_examples())
def test_mouse_coordinates_match_cds_differences(gene):
    case = ProteinAnnotations.example(gene)
    first, second = [case.protein(pid)["sequence"] for pid in case.proteins.index]
    assert len(first) == len(second)
    diff = [i for i, (a, b) in enumerate(zip(first, second), 1) if a != b]
    for f in case.annotation_records():
        assert f["evidence"]["positions"] == diff
        assert f["evidence"]["taxon_id"] == 10090
        assert (f["start"], f["end"]) == (diff[0], diff[-1])


def test_identity_and_decisions_are_not_inferred_from_length():
    store = ProteinAnnotations.example("Myl6")
    records = store.records()
    tid = next(iter(records))
    base = records[tid]
    for attr, bad in [("sequence_sha256", "x"), ("taxon_id", 0), ("length", 999)]:
        with pytest.raises(ValueError, match="fingerprint"):
            store.overlay({tid: dict(base, **{attr: bad})}, show_candidates=True)
    assert not store.overlay({tid: dict(base, transcript_id=tid + ".other")}, show_candidates=True)[tid][
        "annotations"
    ]
    f, g = store.annotation_records()
    for item, decision in [(f, "accepted"), (g, "rejected")]:
        store.review_feature(item["annotation_id"], decision=decision, actor="test", reason="test")
    loaded = ProteinAnnotations.loads(store.dumps())
    assert [a["status"] for a in loaded.records(show_candidates=True)[tid]["annotations"]] == ["accepted"]
    assert [a["status"] for a in loaded.records()[tid]["annotations"]] == ["accepted"]
    assert len(loaded.annotation_records()[-1]["history"]) == 2
    for key, value in [("end", 0), ("status", "candidate"), ("sequence_sha256", "bad")]:
        d = json.loads(loaded.dumps())
        d["annotations"][0][key] = value
        with pytest.raises(ValueError):
            ProteinAnnotations.loads(json.dumps(d))
    assert not records[tid]["annotations"]


def test_filters_check_repeat_counts_and_keep_region_colours():
    f = dict(id="PF00234", start=1, end=10, desc="Example")
    membrane = dict(id="TRANSMEMBRANE", start=4, end=6)
    signal = dict(id="SIGNAL_PEPTIDE", start=1, end=2)
    data = {
        "a": dict(length=20, raw_features=[f, dict(f, start=11, end=20), membrane, signal]),
        "b": dict(length=20, raw_features=[f, membrane]),
    }
    hits = protein_track_features(data, variable_only=True)
    assert [h["id"] for h in hits["a"]] == ["PF00234", "PF00234", "SIGNAL_PEPTIDE"]
    assert len(hits["b"]) == 1
    assert len(protein_track_features(data, feature_groups=["signal"])["a"]) == 1
    assert not any(protein_track_features(data, feature_groups=[]).values())
