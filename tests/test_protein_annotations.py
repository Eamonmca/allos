"""The offline store retains v1 reference identity, evidence and review history."""

import json
from hashlib import sha256

import pytest

from allos.protein_annotations import ProteinAnnotations

SOURCE = dict(uri="file:example", title="Example", locator="A.1", version="v1")
REF = dict(name="A", gene_name="G", taxon_id=10090, source=SOURCE)
EVIDENCE = dict(reference="A.1", taxon_id=10090, method="test", actor="AB", mapping="direct")


@pytest.fixture
def store():
    db = ProteinAnnotations()
    db.add_protein(
        "A.1", "m qx\n", **REF, transcript_ids=["a.1", "a.2"], transcript_names={"a.1": "iso1"}
    )
    return db


def add(db, **kwargs):
    args = dict(
        protein_id="A.1",
        label="Interval",
        start=0,
        end=3,
        feature_type="comparison",
        coordinate_system="0-based-half-open",
        sequence_sha256=sha256(b"MQX").hexdigest(),
        source=SOURCE,
        evidence=EVIDENCE,
    )
    return db.add_feature(**(args | kwargs))


def test_review_roundtrip_and_isolation(store, tmp_path):
    p = store.protein("A.1")
    assert p["sequence"] == "MQX"
    assert p["sequence_sha256"] == sha256(b"MQX").hexdigest()
    f = add(store)
    assert (f["start"], f["end"], f["coordinate_system"]) == (1, 3, "1-based-inclusive")
    assert f["evidence"]["input_coordinates"] == dict(
        start=0, end=3, coordinate_system="0-based-half-open"
    )
    assert "input_coordinates" not in EVIDENCE
    key = f["annotation_id"]
    f["history"].clear()
    store.annotations.at[key, "history"].clear()
    store.proteins.at["A.1", "source"].clear()
    store.review_feature(key, decision="accepted", actor="CD", reason="Checked against v1")
    store.review_feature(key, decision="rejected", actor="EF", reason="Superseded")
    assert [r["status"] for r in store.annotations.at[key, "history"]] == [
        "candidate",
        "accepted",
        "rejected",
    ]
    path = store.save(tmp_path / "store.json")
    with pytest.raises(FileExistsError):
        ProteinAnnotations().save(path)
    restored = ProteinAnnotations.load(path)
    assert restored.dumps() == store.dumps()
    assert restored.protein("A.1")["source"] == SOURCE
    part = restored.subset(transcript_ids="a.2")
    assert part.protein("A.1")["transcript_ids"] == ["a.2"]
    assert part.protein("A.1")["transcript_names"] == {}
    part.review_feature(key, decision="candidate", actor="AB", reason="Reassessing")
    assert restored.annotations.at[key, "status"] == "rejected"
    assert restored.subset(["a"]).annotations.empty


@pytest.mark.parametrize(("gene", "length", "mismatches"), [("Myl6", 151, 5), ("Pkm", 531, 22)])
def test_v1_comparisons(gene, length, mismatches):
    db = ProteinAnnotations.example(gene)
    assert len(db.proteins) == len(db.annotations) == 2
    assert (db.proteins.length == length).all()
    a, b = [db.protein(pid)["sequence"] for pid in db.proteins.index]
    diff = [i for i, (x, y) in enumerate(zip(a, b, strict=True), 1) if x != y]
    assert len(diff) == mismatches
    for f in db.annotations.itertuples():
        assert f.status == "candidate" and f.feature_type == "comparison"
        assert diff == f.evidence["positions"]
        assert (f.start, f.end) == (min(diff), max(diff))


@pytest.mark.parametrize(
    "bad",
    [
        {"sequence_sha256": "bad"},
        {"start": True},
        {"end": 2.5},
        {"end": 4},
        {"end": 0},
        {"coordinate_system": "unknown"},
        {"label": " "},
        {"source": SOURCE | {"version": ""}},
        {"evidence": EVIDENCE | {"taxon_id": 9606}},
        {"evidence": EVIDENCE | {"mapping": None}},
    ],
)
def test_bad_candidate_does_not_change_store(store, bad):
    with pytest.raises(ValueError):
        add(store, **bad)
    assert store.annotations.empty


def test_new_references_and_decisions_cannot_overwrite(store):
    with pytest.raises(ValueError, match="Duplicate"):
        store.add_protein("A.1", "M", **REF)
    with pytest.raises(ValueError, match="linked"):
        store.add_protein("A.2", "M", **REF, transcript_ids=["a.1"])
    with pytest.raises(ValueError, match="letters"):
        store.add_protein("A.2", "M*", **REF)
    f = add(store, start=1, end=1, coordinate_system="1-based-inclusive")
    with pytest.raises(ValueError, match="reason"):
        store.review_feature(f["annotation_id"], decision="accepted", actor="CD", reason="")
    assert store.annotations.iloc[0].status == "candidate"


@pytest.mark.parametrize(
    "change",
    [
        lambda d: d.update(schema_version=True),
        lambda d: d["annotations"][0]["evidence"].update(score=float("inf")),
        lambda d: d["proteins"].append(d["proteins"][0]),
        lambda d: d["annotations"].append(d["annotations"][0]),
        lambda d: d["proteins"][0].update(sequence="MXQ"),
        lambda d: d["annotations"][0].update(start=1.0),
        lambda d: d["annotations"][0]["evidence"]["input_coordinates"].update(start=1),
        lambda d: d["annotations"][0].update(status="accepted"),
        lambda d: d["annotations"][0]["history"][0].update(status="accepted"),
        lambda d: d["annotations"][0].update(protein_id="A.2"),
    ],
)
def test_inconsistent_v1_snapshot_fails_on_load(store, change):
    add(store)
    obj = json.loads(store.dumps())
    change(obj)
    with pytest.raises(ValueError):
        ProteinAnnotations.loads(json.dumps(obj))


def test_bin1_domains_are_specific_to_the_reference():
    db = ProteinAnnotations.example("Bin1")
    assert set(db.annotations.status) == {"candidate"}
    assert set(db.annotations.label) == {"BAR", "SH3_9"}
    for pid, row in db.proteins.iterrows():
        linked = db.subset(row.transcript_ids[0])
        assert linked.proteins.index.tolist() == [pid]
        assert linked.annotations.sequence_sha256.tolist() == [row.sequence_sha256] * 2
        assert {e["reference"] for e in linked.annotations.evidence} == {pid}
