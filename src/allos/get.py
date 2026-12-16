"""Recover transcript models without reopening the original GTF."""

from pathlib import Path

import pandas as pd
from anndata import AnnData

from .transcript_data import COORDINATES, MODELS, SCHEMA, TranscriptData, _check_locus


def transcripts(
    adata: AnnData, *, gene: str | None = None, reference_fasta: str | Path | None = None
) -> TranscriptData:
    """Retrieve annotated models, optionally restricted to a symbol or stable ID.

    The result contains only measured transcripts with matching structures.
    Use the complete count matrix to calculate gene totals or transcript usage.
    A FASTA supplied for sequence queries remains external to AnnData.
    """
    if MODELS not in adata.varm:
        raise ValueError("No transcript models. Call al.pp.annotate_transcripts(adata, gtf) first.")
    meta = adata.uns.get("allos", {})
    if (
        not isinstance(meta, dict)
        or meta.get("schema") != SCHEMA
        or meta.get("coordinates") != COORDINATES
        or not meta.get("gtf_sha256")
    ):
        raise ValueError("Missing or unsupported Allos transcript metadata.")
    table = adata.varm[MODELS]
    if not isinstance(table, pd.DataFrame) or not {
        "reference_id",
        "chrom",
        "strand",
        "gene_id",
        "transcript_name",
        "biotype",
        "protein_id",
        "intervals",
    }.issubset(table):
        raise ValueError("Incomplete Allos transcript table.")
    if not adata.var_names.is_unique or "gene_symbol" not in adata.var:
        raise ValueError("Expected unique transcript IDs and var['gene_symbol'].")
    ids = table["reference_id"]
    matched = ids.ne("")
    if ids.isna().any() or not pd.Index(ids[matched]).equals(adata.var_names[matched]):
        raise ValueError("Transcript IDs changed after annotation. Attach the correct GTF again.")
    if gene is not None:
        symbols = adata.var["gene_symbol"].eq(gene)
        if symbols.any():
            _check_locus(table.loc[symbols, "gene_id"], gene)
            matched &= symbols
        else:
            matched &= table["gene_id"].eq(gene) & (gene != "")
    frame = table.loc[matched].drop(columns="reference_id")
    frame["gene_symbol"] = adata.var.loc[matched, "gene_symbol"].astype(object)
    return TranscriptData._from_table(frame, meta["gtf_sha256"], reference_fasta)
