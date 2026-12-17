"""Read transcript models from plain or compressed GTF annotations."""

import gzip
import hashlib
import json
import re
import warnings
from array import array
from collections.abc import Mapping
from pathlib import Path

import pandas as pd

from ..transcript_data import TranscriptData

_FIELDS = ("gene_symbol", "chrom", "strand", "gene_id", "transcript_name", "biotype", "protein_id")
_KEYS = {*_FIELDS, "transcript_id", "transcript_version", "protein_version"}
_ALIASES = {
    "gene_name": "gene_symbol",
    "transcript_biotype": "biotype",
    "transcript_type": "biotype",
}
_FEATURES = ("exon", "CDS", "5UTR", "3UTR", "UTR", "start_codon", "stop_codon")
_KINDS = {name: i for i, name in enumerate(_FEATURES)}
_UTR = {"five_prime_utr": "5UTR", "three_prime_utr": "3UTR"}
_ENSEMBL = re.compile(r"(ENS[A-Z]*T[0-9]+)(?:\.([0-9]+))?")
_PROTEIN = re.compile(r"(ENS[A-Z]*P[0-9]+)(?:\.([0-9]+))?")
_ATTRIBUTE = re.compile(r'\s*([^\s;=]+)\s+(?:"((?:[^"\\]|\\.)*)"|([^";]+))\s*(?:;|$)')


def _merge(meta, fields, context):
    for key, value in fields.items():
        if meta.setdefault(key, value) != value:
            raise ValueError(f"{context}: conflicting {key}")


def _attributes(text, line):
    """Read quoted values including embedded semicolons and unquoted versions."""
    attrs = {}
    pos = 0
    while pos < len(text):
        match = _ATTRIBUTE.match(text, pos)
        if not match:
            raise ValueError(f"GTF line {line}: invalid attributes near {text[pos : pos + 40]!r}")
        key, quoted, raw = match.groups()
        key = _ALIASES.get(key, key)
        if key in _KEYS:
            value = (quoted.replace(r"\"", '"') if quoted is not None else raw).strip()
            if value and value != ".":
                if attrs.setdefault(key, value) != value:
                    raise ValueError(f"GTF line {line}: conflicting {key}")
        pos = match.end()
    return attrs


def _transcript_id(attrs, versions, line):
    tid = attrs.pop("transcript_id", "")
    if not tid:
        raise ValueError(f"GTF line {line}: missing transcript_id")
    version = attrs.pop("transcript_version", None)
    match = _ENSEMBL.fullmatch(tid)
    if not match or not (version or match[2]):
        return tid
    base, suffix = match.groups()
    if version and (not version.isdecimal() or suffix and version != suffix):
        raise ValueError(f"GTF line {line}: conflicting transcript_version for {tid}")
    tid = f"{base}.{version or suffix}"
    if versions.setdefault(base, tid) != tid:
        versions[base] = None
    return tid


def _protein_version(attrs, line):
    """Normalise separate Ensembl protein versions before merging GTF rows."""
    match = _PROTEIN.fullmatch(attrs.get("protein_id", ""))
    if not match:
        return
    base, suffix = match.groups()
    if suffix:
        attrs["protein_id"] = base
        if attrs.setdefault("protein_version", suffix) != suffix:
            raise ValueError(f"GTF line {line}: conflicting protein_version for {base}")


def _intervals(tid, packed):
    blocks = {}
    items = iter(packed)
    for kind, start, end, phase in zip(items, items, items, items, strict=True):
        name = _FEATURES[kind]
        block = [start, end]
        if name == "CDS":
            block.append(None if phase < 0 else phase)
        blocks.setdefault(name, []).append(block)
    if "exon" not in blocks:
        return None
    for intervals in blocks.values():
        intervals.sort(key=lambda pair: pair[0])
    exons = blocks["exon"]
    if any(left[1] > right[0] for left, right in zip(exons, exons[1:], strict=False)):
        raise ValueError(f"Overlapping exons for {tid}")
    return json.dumps(blocks, separators=(",", ":"))


def read_gtf(
    path: str | Path,
    *,
    reference_fasta: str | Path | None = None,
    gene_name_map: Mapping[str, str] | pd.Series | None = None,
) -> TranscriptData:
    """Load a reusable transcript reference from a GTF or gzipped GTF.

    Exons are required for each model. Transcript IDs retain their versions,
    including versions stored separately in Ensembl's ``transcript_version``.
    Ensembl protein IDs also retain a separate ``protein_version`` suffix.
    The reference keeps coordinates in ascending genomic order on both
    strands, with zero-based starts and exclusive ends. Gene symbols come
    from ``gene_name`` or ``gene_symbol`` when available. Pass ``gene_name_map``
    to assign names by exact transcript ID. A local ``reference_fasta`` is
    optional and is opened only for sequence queries.
    """
    return TranscriptData(path, reference_fasta=reference_fasta, gene_name_map=gene_name_map)


def _parse_gtf(path):
    digest = hashlib.sha256()
    models, versions = {}, {}
    with open(path, "rb") as stream:
        compressed = stream.read(2) == b"\x1f\x8b"
    opener = gzip.open if compressed else open
    with opener(path, "rb") as stream:
        for line, raw in enumerate(stream, 1):
            digest.update(raw)
            if raw.startswith(b"#") or not raw.strip():
                continue
            fields = raw.decode("utf-8").rstrip().split("\t", 8)
            if len(fields) != 9:
                raise ValueError(f"GTF line {line}: expected nine columns")
            chrom, _, feature, start, end, _, strand, phase, text = fields
            feature = _UTR.get(feature.lower(), feature)
            if feature not in _KINDS and feature != "transcript":
                continue
            if chrom in {"", "."} or strand not in {"+", "-"}:
                raise ValueError(f"GTF line {line}: invalid chromosome or strand")
            if not (start.isdecimal() and end.isdecimal() and 1 <= int(start) <= int(end)):
                raise ValueError(f"GTF line {line}: invalid coordinates")
            if feature == "CDS" and phase not in {".", "0", "1", "2"}:
                raise ValueError(f"GTF line {line}: invalid CDS phase")
            attrs = _attributes(text, line)
            tid = _transcript_id(attrs, versions, line)
            _protein_version(attrs, line)
            attrs.update(chrom=chrom, strand=strand)
            if tid not in models:
                # Store four integers per feature until the final transcript order is known.
                models[tid] = (attrs, array("q"))
            else:
                _merge(models[tid][0], attrs, f"GTF line {line} ({tid})")
            if feature != "transcript":
                frame = int(phase) if feature == "CDS" and phase != "." else -1
                models[tid][1].extend((_KINDS[feature], int(start) - 1, int(end), frame))

    # Transcript lines can declare a version that the exon lines omit, or vice versa.
    for base, tid in versions.items():
        if base not in models:
            continue
        if tid is None:
            raise ValueError(f"Ambiguous transcript version for {base}")
        meta, packed = models.pop(base)
        _merge(models[tid][0], meta, tid)
        models[tid][1].extend(packed)

    rows = {}
    skipped = 0
    for tid in list(models):
        meta, packed = models.pop(tid)
        if "protein_version" in meta and _PROTEIN.fullmatch(meta.get("protein_id", "")):
            if not meta["protein_version"].isdecimal():
                raise ValueError(f"Invalid protein_version for {tid}")
            meta["protein_id"] += "." + meta["protein_version"]
        intervals = _intervals(tid, packed)
        if intervals is None:
            skipped += 1
            continue
        rows[tid] = (*[meta.get(name, "") for name in _FIELDS], intervals)
    if not rows:
        raise ValueError("No transcripts with exons in the GTF.")
    if skipped:
        warnings.warn(f"Skipped {skipped} transcript(s) without exons.", stacklevel=2)
    table = pd.DataFrame.from_dict(rows, orient="index", columns=[*_FIELDS, "intervals"])
    return table, digest.hexdigest()


def _write_gtf(table, path, include_cds):
    """Export model coordinates as one-based closed GTF intervals."""
    opener = gzip.open if Path(path).suffix.lower() == ".gz" else open
    names = {"5UTR": "five_prime_UTR", "3UTR": "three_prime_UTR"}
    with opener(path, "wt", encoding="utf-8") as stream:
        for row in table.itertuples():
            fields = {
                "gene_id": row.gene_id,
                "transcript_id": row.Index,
                "gene_name": row.gene_symbol,
                "transcript_name": row.transcript_name,
                "transcript_biotype": row.biotype,
                "protein_id": row.protein_id if include_cds else "",
            }
            attrs = " ".join(
                f"{key} {json.dumps(value, ensure_ascii=False)};"
                for key, value in fields.items()
                if value
            )
            blocks = json.loads(row.intervals)
            exons = blocks["exon"]
            span = [exons[0][0], exons[-1][1]]
            for kind, intervals in {"transcript": [span], **blocks}.items():
                if not include_cds and kind in {"CDS", "start_codon", "stop_codon"}:
                    continue
                feature = names.get(kind, kind)
                for i, block in enumerate(intervals):
                    start, end = block[:2]
                    phase = block[2] if kind == "CDS" and block[2] is not None else "."
                    extra = ""
                    if kind == "exon":
                        number = i + 1 if row.strand == "+" else len(exons) - i
                        extra = f' exon_number "{number}";'
                    stream.write(
                        f"{row.chrom}\tAllos\t{feature}\t{start + 1}\t{end}\t.\t"
                        f"{row.strand}\t{phase}\t{attrs}{extra}\n"
                    )
