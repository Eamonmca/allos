"""Bind reviewed protein references to exact, measured transcript models."""

import json
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from warnings import warn

import pandas as pd
from anndata import AnnData

from . import _genes
from ._coding import coding_model
from ._usage import _select
from .protein_annotations import ProteinAnnotations
from .transcript_data import TranscriptData

PROTEINS = "allos_proteins"
_COLUMNS = ["reference_id", "identity", "snapshot", "checksum"]


def _checksum(row, digest, identity, snapshot):
    # A renamed, replaced or edited model must not inherit residue coordinates.
    parts = (digest, row.chrom, row.strand, row.protein_id, row.intervals, identity, snapshot)
    return sha256(json.dumps(parts).encode()).hexdigest()


def _unpack(adata, link, row):
    digest = adata.uns["allos"]["gtf_sha256"]
    symbol = adata.var.at[row.Index, "gene_symbol"]
    if link.checksum != _checksum(row, digest, link.identity, link.snapshot):
        raise ValueError(f"Stale or corrupt protein annotation for {row.Index!r}.")
    store = ProteinAnnotations.loads(link.snapshot)
    (protein,) = store._proteins.values()
    if adata.uns.get("taxon_id", protein["taxon_id"]) != protein["taxon_id"]:
        raise ValueError(f"Conflicting protein taxon_id for {row.Index!r}.")
    if protein["transcript_ids"] != [row.Index] or protein["gene_name"] != symbol:
        raise ValueError(f"Protein reference no longer matches {row.Index!r}.")
    return protein, store._features.values()


def _table(adata):
    result = adata.varm[PROTEINS]
    if (
        not isinstance(result, pd.DataFrame)
        or list(result) != _COLUMNS
        or result.isna().any(axis=None)
    ):
        raise ValueError("Invalid Allos protein table.")
    ids = result["reference_id"]
    linked = ids.ne("")
    if not pd.Index(ids[linked]).equals(adata.var_names[linked]) or not linked.equals(
        result["snapshot"].ne("")
    ):
        raise ValueError("Transcript IDs changed after protein annotation.")
    return result


def _rows(adata, gene, transcripts):
    """Use the measured axis, including absent models, or a standalone GTF."""
    if isinstance(adata, TranscriptData):
        table = adata._table
        ids = table.index if gene is None else pd.Index(adata.get_transcripts_by_gene_id(gene))
        if gene is not None and ids.empty:
            raise ValueError(f"Unknown gene {gene!r}.")
        symbols, links = table["gene_symbol"], None
    else:
        _genes.check_features(adata)
        table, _ = _genes.checked_models(adata)
        ids = table.index if gene is None else table.index[_genes.gene_mask(adata, gene)]
        symbols = adata.var["gene_symbol"]
        links = _table(adata) if PROTEINS in adata.varm else None
    ids = _select(ids, transcripts, "transcripts")
    for row in table.loc[ids].itertuples():
        tid = row.Index
        symbol = symbols.at[tid]
        p, features, identity = {}, (), None
        if links is not None and links.at[tid, "reference_id"]:
            link = links.loc[tid]
            p, features = _unpack(adata, link, row)
            identity = link.identity
        yield row, symbol, coding_model(row), p, features, identity


def restore(adata, links=None):
    """Reunite links to shared references without overwriting conflicting histories."""
    table, _ = _genes.checked_models(adata)
    if links is None:
        if PROTEINS not in adata.varm:
            raise ValueError("No protein snapshot. Call al.pp.annotate_proteins first.")
        links = _table(adata)
    store = ProteinAnnotations()
    taxon = None
    known = {}
    linked = links.loc[links["reference_id"].ne("")]
    for link, row in zip(linked.itertuples(), table.loc[linked.index].itertuples(), strict=True):
        p, features = _unpack(adata, link, row)
        if taxon is None:
            taxon = p["taxon_id"]
        if p["taxon_id"] != taxon:
            raise ValueError("Conflicting protein taxon_id values.")
        pid = p["protein_id"]
        ids, names = p.pop("transcript_ids"), p.pop("transcript_names")
        signature = (p, {f["annotation_id"] for f in features})
        if known.setdefault(pid, signature) != signature:
            raise ValueError(f"Conflicting protein references or features for {pid!r}.")
        merged = store._proteins.setdefault(pid, dict(p, transcript_ids=[], transcript_names={}))
        merged["transcript_ids"].extend(ids)
        merged["transcript_names"].update(names)
        for f in features:
            if store._features.setdefault(f["annotation_id"], f) != f:
                raise ValueError("Conflicting protein annotation IDs or review histories.")
    return store.validate()


def proteins(
    adata: AnnData | TranscriptData, gene: str | None = None, *, transcripts=None
) -> pd.DataFrame:
    """Summarise the coding models for a gene or an entire transcript panel.

    Select a gene symbol or stable ID and optionally exact transcripts in display
    order. Missing models and missing CDS remain explicit rows. aa_length counts
    complete codons in the spliced GTF CDS, excluding an annotated terminal stop.
    These predictions describe coding potential. identity records
    how a supplied protein reference was matched. A genome FASTA is unnecessary.
    """
    columns = [
        "gene_symbol",
        "transcript_id",
        "protein_id",
        "cds_length",
        "aa_length",
        "status",
        "identity",
        "taxon_id",
        "sequence_sha256",
        "source",
    ]
    rows = [
        (
            symbol,
            row.Index,
            p.get("protein_id", row.protein_id or None),
            m.cds_length,
            m.aa_length,
            m.status,
            identity,
            p.get("taxon_id"),
            p.get("sequence_sha256"),
            p.get("source"),
        )
        for row, symbol, m, p, _, identity in _rows(adata, gene, transcripts)
    ]
    return pd.DataFrame(rows, columns=columns).astype(
        dict.fromkeys(["cds_length", "aa_length", "taxon_id"], "Int64")
    )


def protein_features(
    adata: AnnData, gene: str | None = None, *, transcripts=None, include_candidates: bool = False
) -> pd.DataFrame:
    """Return one row per transcript and accepted feature, with its source and evidence.

    Set include_candidates=True to also inspect unreviewed features. Rejected
    assertions remain in the snapshot only. start and end are one-based inclusive
    residues. genomic_blocks lists zero-based, end-exclusive intervals in translation
    order. A split codon contributes bases to both blocks. An empty table gives
    no evidence for feature loss.
    """
    if not isinstance(include_candidates, bool):
        raise TypeError("include_candidates must be a boolean.")
    columns = [
        "gene_symbol",
        "transcript_id",
        "protein_id",
        "annotation_id",
        "feature_type",
        "label",
        "start",
        "end",
        "status",
        "chrom",
        "strand",
        "genomic_blocks",
        "identity",
        "taxon_id",
        "sequence_sha256",
        "source",
        "evidence",
        "history",
    ]
    result = []
    for row, symbol, model, p, features, identity in _rows(adata, gene, transcripts):
        for f in features:
            if f["status"] == "accepted" or (include_candidates and f["status"] == "candidate"):
                result.append(
                    dict(
                        f,
                        gene_symbol=symbol,
                        transcript_id=row.Index,
                        chrom=row.chrom,
                        strand=row.strand,
                        identity=identity,
                        taxon_id=p["taxon_id"],
                        genomic_blocks=model.project(f["start"], f["end"]),
                    )
                )
    return pd.DataFrame(result, columns=columns)


def annotate_proteins(
    adata: AnnData,
    annotations: ProteinAnnotations | str | Path,
    *,
    taxon_id: int,
    reference_fasta: str | Path | None = None,
    overwrite: bool = False,
) -> None:
    """Attach an offline ProteinAnnotations snapshot to matching transcript IDs in place.

    Pass a store or the path to its v1 JSON. Supply the organism's NCBI taxon ID.
    Require the same gene symbol, exact transcript and protein IDs, and CDS length.
    An optional genome FASTA additionally checks the full translated sequence and
    is required if the GTF omits the protein ID. A conflicting ID is never ignored.
    No lookup by gene name, version stripping or canonical-isoform substitution.

    Only matching references, short protein sequences, evidence and review histories
    are saved in varm["allos_proteins"]. The genome and its path stay external.
    Calls can add other genes. overwrite=True replaces only matching transcript rows.
    """
    if adata.is_view:
        raise ValueError("Use .copy() before annotating an AnnData view.")
    if (
        type(taxon_id) is not int
        or taxon_id <= 0
        or adata.uns.get("taxon_id", taxon_id) != taxon_id
    ):
        raise ValueError("Supply the matching positive integer taxon_id.")
    if not isinstance(overwrite, bool):
        raise TypeError("overwrite must be a boolean.")
    _genes.check_features(adata)
    table, matched = _genes.checked_models(adata)
    store = (
        annotations.validate()
        if isinstance(annotations, ProteinAnnotations)
        else ProteinAnnotations.load(annotations)
    )
    by_tid = {tid: p for p in store._proteins.values() for tid in p["transcript_ids"]}
    ids = table.index[matched & table.index.isin(by_tid)]
    if not len(ids):
        raise ValueError("No matching transcript models. Check exact transcript IDs and versions.")
    links = (
        _table(adata).astype(object).copy()
        if PROTEINS in adata.varm
        else pd.DataFrame("", index=table.index, columns=_COLUMNS)
    )
    if not overwrite and links.loc[ids, "reference_id"].ne("").any():
        raise ValueError("Protein already attached. Use overwrite=True to replace matching rows.")
    features = defaultdict(list)
    for f in store._features.values():
        features[f["protein_id"]].append(f)
    digest = adata.uns["allos"]["gtf_sha256"]
    td = TranscriptData._from_table(table.loc[ids], digest, reference_fasta)
    identity = "protein_id" if reference_fasta is None else "sequence"
    updates = []
    for row in table.loc[ids].itertuples():
        tid = row.Index
        p = by_tid[tid]
        if p["taxon_id"] != taxon_id or p["gene_name"] != adata.var.at[tid, "gene_symbol"]:
            raise ValueError(f"Conflicting taxon_id or gene symbol for {tid!r}.")
        if row.protein_id and row.protein_id != p["protein_id"]:
            raise ValueError(f"Conflicting protein ID for {tid!r}. Check versions.")
        model = coding_model(row)
        if model.aa_length != p["length"]:
            raise ValueError(f"CDS length or phase mismatch for {tid!r} ({model.status}).")
        if reference_fasta is None:
            if not row.protein_id:
                raise ValueError(f"No protein ID for {tid!r}. Supply reference_fasta.")
        elif td.get_protein_sequence(tid) != p["sequence"]:
            raise ValueError(f"Translated sequence mismatch for {tid!r}.")
        names = {t: name for t, name in p["transcript_names"].items() if t == tid}
        subset = dict(p, transcript_ids=[tid], transcript_names=names)
        snapshot = json.dumps(
            dict(
                format="allos.protein_data",
                schema_version=1,
                proteins=[subset],
                annotations=features[p["protein_id"]],
            ),
            sort_keys=True,
            allow_nan=False,
            separators=(",", ":"),
        )
        updates.append((tid, identity, snapshot, _checksum(row, digest, identity, snapshot)))
    links.loc[ids, :] = pd.DataFrame(updates, index=ids, columns=_COLUMNS)
    if PROTEINS in adata.varm:
        # Validate the combined result before mutating any attached records.
        restore(adata, links)
    if len(ids) < len(by_tid):
        warn(f"Matched {len(ids)} of {len(by_tid)} protein transcript links.", stacklevel=2)
    adata.varm[PROTEINS] = links
