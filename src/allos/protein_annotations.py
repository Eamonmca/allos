"""Portable protein references and review histories in the Allos v1 JSON format."""

import json
import os
from copy import deepcopy
from datetime import UTC, datetime
from hashlib import sha256
from math import isfinite
from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import uuid4

import pandas as pd

_AA = "1-based-inclusive"
_PROTEIN = (
    "protein_id name gene_name taxon_id transcript_ids transcript_names length "
    "sequence_sha256 source created_at"
).split()
_FEATURE = (
    "annotation_id protein_id label feature_type start end coordinate_system "
    "sequence_sha256 source evidence status history"
).split()


def _now():
    return datetime.now(UTC).isoformat()


def _text(record, fields):
    if not isinstance(record, dict):
        raise ValueError(f"Expected an object with fields {fields}.")
    for field in fields.split():
        value = record.get(field)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{field} must be nonempty text.")


def _json_copy(value):
    return json.loads(json.dumps(value, allow_nan=False))


def _check_protein(p):
    _text(p, "protein_id sequence name gene_name created_at")
    _text(p.get("source"), "uri title locator version")
    if type(p.get("taxon_id")) is not int or p["taxon_id"] <= 0:
        raise ValueError("taxon_id must be a positive integer.")
    seq = p["sequence"]
    if not seq.isascii() or not seq.isalpha() or not seq.isupper():
        raise ValueError("Expected amino-acid letters without stop characters.")
    if (
        type(p.get("length")) is not int
        or p["length"] != len(seq)
        or p.get("sequence_sha256") != sha256(seq.encode()).hexdigest()
    ):
        raise ValueError("Protein length or sequence fingerprint mismatch.")
    ids, names = p.get("transcript_ids"), p.get("transcript_names")
    if (
        not isinstance(ids, list)
        or not all(isinstance(t, str) and t.strip() for t in ids)
        or len(set(ids)) != len(ids)
    ):
        raise ValueError("Expected unique nonempty transcript IDs.")
    if (
        not isinstance(names, dict)
        or not names.keys() <= set(ids)
        or not all(isinstance(v, str) for v in names.values())
    ):
        raise ValueError("transcript_names must map linked transcript IDs to names.")


def _coordinates(start, end, coordinate_system):
    if type(start) is not int or type(end) is not int:
        raise ValueError("Residue coordinates must be integers.")
    if coordinate_system == "0-based-half-open":
        start += 1
    elif coordinate_system != _AA:
        raise ValueError("Unknown protein coordinate system.")
    return start, end


def _check_review(event):
    _text(event, "status actor reason time")
    if event["status"] not in ("candidate", "accepted", "rejected"):
        raise ValueError("Unknown review decision.")


def _check_feature(f, proteins):
    _text(f, "annotation_id protein_id label feature_type")
    _text(f.get("source"), "uri title locator version")
    evidence = f.get("evidence")
    _text(evidence, "reference method actor mapping")
    p = proteins.get(f["protein_id"])
    if p is None or f.get("sequence_sha256") != p["sequence_sha256"]:
        raise ValueError("Unknown protein or reference sequence fingerprint mismatch.")
    if type(evidence.get("taxon_id")) is not int or evidence["taxon_id"] != p["taxon_id"]:
        raise ValueError("Evidence taxon_id must match the protein.")
    original = evidence.get("input_coordinates")
    _text(original, "coordinate_system")
    aa = _coordinates(original.get("start"), original.get("end"), original["coordinate_system"])
    if f.get("coordinate_system") != _AA or _coordinates(f.get("start"), f.get("end"), _AA) != aa:
        raise ValueError("Residue coordinates disagree with the original input.")
    if not 1 <= aa[0] <= aa[1] <= p["length"]:
        raise ValueError("Feature is outside the protein sequence.")
    history = f.get("history")
    if not isinstance(history, list) or not history:
        raise ValueError("Missing review history.")
    for event in history:
        _check_review(event)
    if (
        history[0]["status"] != "candidate"
        or history[0]["actor"] != evidence["actor"]
        or history[-1]["status"] != f.get("status")
    ):
        raise ValueError("Feature disagrees with review history.")


def _index(rows, key):
    if not isinstance(rows, list):
        raise ValueError(f"Expected a list of records with {key}.")
    result = {}
    for row in rows:
        _text(row, key)
        if row[key] in result:
            raise ValueError(f"Duplicate {key}.")
        result[row[key]] = row
    return result


class ProteinAnnotations:
    """Offline reference sequences with exact transcript links and sourced features.

    Residues are one-based and inclusive. Each feature starts as a candidate.
    Review decisions append to its history. Accessors return independent copies.
    """

    def __init__(self):
        self._proteins = {}
        self._features = {}
        self._linked = set()

    @classmethod
    def from_adata(cls, adata):
        """Recover an independent store, including rejected assertions, from saved rows.

        Slice the AnnData first to export only selected transcript links.
        """
        from ._proteins import restore

        return restore(adata)

    @classmethod
    def example(cls, gene: str):
        """Load candidate mouse domains (Bin1) or residue comparisons (Myl6, Pkm)."""
        gene = str(gene).capitalize()
        if gene not in ("Bin1", "Myl6", "Pkm"):
            raise ValueError("Choose Bin1, Myl6 or Pkm.")
        return cls.load(Path(__file__).parent / "resources" / "mouse" / f"{gene}.protein.json")

    @property
    def proteins(self) -> pd.DataFrame:
        """Reference metadata indexed by exact protein ID, excluding sequences."""
        return pd.DataFrame(deepcopy(list(self._proteins.values())), columns=_PROTEIN).set_index(
            "protein_id"
        )

    @property
    def annotations(self) -> pd.DataFrame:
        """All assertions, including rejected features, with evidence and review history."""
        return pd.DataFrame(deepcopy(list(self._features.values())), columns=_FEATURE).set_index(
            "annotation_id"
        )

    def protein(self, protein_id: str) -> dict:
        """Return one complete record, including the amino-acid sequence."""
        return deepcopy(self._proteins[protein_id])

    def add_protein(
        self,
        protein_id,
        sequence,
        *,
        name,
        gene_name,
        taxon_id,
        source,
        transcript_ids=None,
        transcript_names=None,
    ) -> dict:
        """Register a sequence with a source containing uri, title, locator and version."""
        _text({"protein_id": protein_id, "sequence": sequence}, "protein_id sequence")
        if protein_id in self._proteins:
            raise ValueError("Duplicate protein_id.")
        if isinstance(transcript_ids, str):
            raise ValueError("Pass a list of transcript IDs.")
        if not sequence.isascii():
            raise ValueError("Expected ASCII amino-acid letters.")
        sequence = "".join(sequence.split()).upper()
        p = dict(
            protein_id=protein_id,
            sequence=sequence,
            name=name,
            gene_name=gene_name,
            taxon_id=taxon_id,
            source=_json_copy(source),
            length=len(sequence),
            sequence_sha256=sha256(sequence.encode()).hexdigest(),
            transcript_ids=[] if transcript_ids is None else list(transcript_ids),
            transcript_names={} if transcript_names is None else dict(transcript_names),
            created_at=_now(),
        )
        _check_protein(p)
        if not self._linked.isdisjoint(p["transcript_ids"]):
            raise ValueError("Transcript already linked to a protein.")
        self._proteins[protein_id] = p
        self._linked.update(p["transcript_ids"])
        return deepcopy(p)

    def add_feature(
        self,
        protein_id,
        label,
        start,
        end,
        *,
        feature_type,
        sequence_sha256,
        source,
        evidence,
        coordinate_system=_AA,
    ) -> dict:
        """Add a candidate with reference, taxon_id, method, actor and mapping in evidence.

        Supply the reference sequence digest and a versioned source as for add_protein.
        Both 1-based-inclusive and 0-based-half-open inputs retain original coordinates.
        """
        evidence = _json_copy(evidence)
        _text(evidence, "actor")
        evidence["input_coordinates"] = dict(
            start=start, end=end, coordinate_system=coordinate_system
        )
        start, end = _coordinates(start, end, coordinate_system)
        event = dict(
            status="candidate", actor=evidence["actor"], reason="Imported assertion", time=_now()
        )
        f = dict(
            annotation_id=str(uuid4()),
            protein_id=protein_id,
            label=label,
            feature_type=feature_type,
            start=start,
            end=end,
            coordinate_system=_AA,
            sequence_sha256=sequence_sha256,
            source=_json_copy(source),
            evidence=evidence,
            status="candidate",
            history=[event],
        )
        _check_feature(f, self._proteins)
        self._features[f["annotation_id"]] = f
        return deepcopy(f)

    def review_feature(self, annotation_id, *, decision, actor, reason) -> dict:
        """Append a decision of accepted, rejected or candidate with its rationale."""
        event = dict(status=decision, actor=actor, reason=reason, time=_now())
        _check_review(event)
        f = self._features[annotation_id]
        f["history"].append(event)
        f["status"] = decision
        return deepcopy(f)

    def subset(self, transcript_ids=None, *, protein_ids=None):
        """Copy selected references and histories, trimming links to selected transcripts."""
        if transcript_ids is not None and protein_ids is not None:
            raise ValueError("Choose transcript_ids or protein_ids.")

        def ids(values):
            return {values} if isinstance(values, str) else set(values)

        result = type(self)()
        wanted = None if transcript_ids is None else ids(transcript_ids)
        pids = self._proteins.keys() if protein_ids is None else ids(protein_ids)
        if not pids <= self._proteins.keys():
            raise KeyError("Unknown protein ID.")
        for pid, p in self._proteins.items():
            if pid not in pids or (wanted is not None and wanted.isdisjoint(p["transcript_ids"])):
                continue
            r = deepcopy(p)
            if wanted is not None:
                r["transcript_ids"] = [t for t in r["transcript_ids"] if t in wanted]
                r["transcript_names"] = {
                    t: n for t, n in r["transcript_names"].items() if t in wanted
                }
            result._proteins[pid] = r
        result._features = {
            k: deepcopy(f) for k, f in self._features.items() if f["protein_id"] in result._proteins
        }
        return result.validate()

    def validate(self):
        """Check identifiers, sequence hashes, feature bounds and review consistency."""
        linked = set()
        for pid, p in self._proteins.items():
            _check_protein(p)
            if p["protein_id"] != pid or linked.intersection(p["transcript_ids"]):
                raise ValueError("Protein ID mismatch or transcript linked to multiple proteins.")
            linked.update(p["transcript_ids"])
        for key, f in self._features.items():
            _check_feature(f, self._proteins)
            if f["annotation_id"] != key:
                raise ValueError("Annotation ID mismatch.")
        self._linked = linked
        return self

    def dumps(self) -> str:
        """Validate and serialise a portable Allos v1 snapshot."""
        self.validate()
        data = dict(
            format="allos.protein_data",
            schema_version=1,
            proteins=list(self._proteins.values()),
            annotations=list(self._features.values()),
        )
        return json.dumps(data, indent=2, allow_nan=False, ensure_ascii=False) + "\n"

    @classmethod
    def loads(cls, data: str | bytes):
        """Validate and read an Allos v1 JSON string or bytes."""

        def finite_number(token):
            value = float(token)
            if not isfinite(value):
                raise ValueError(f"Invalid JSON number {token}.")
            return value

        obj = json.loads(data, parse_float=finite_number, parse_constant=finite_number)
        if (
            not isinstance(obj, dict)
            or obj.get("format") != "allos.protein_data"
            or type(obj.get("schema_version")) is not int
            or obj["schema_version"] != 1
        ):
            raise ValueError("Unsupported protein store.")
        result = cls()
        result._proteins = _index(obj.get("proteins"), "protein_id")
        result._features = _index(obj.get("annotations"), "annotation_id")
        return result.validate()

    @classmethod
    def load(cls, path: str | Path):
        """Read a local JSON snapshot."""
        return cls.loads(Path(path).read_bytes())

    def save(self, path: str | Path) -> Path:
        """Publish a complete snapshot atomically, refusing to replace any existing file."""
        path = Path(path).absolute()
        payload = self.dumps()
        tmp = NamedTemporaryFile(dir=path.parent, delete=False)
        try:
            with tmp:
                tmp.write(payload.encode())
                tmp.flush()
                os.fsync(tmp.fileno())
            os.link(tmp.name, path)
        finally:
            Path(tmp.name).unlink(missing_ok=True)
        return path
