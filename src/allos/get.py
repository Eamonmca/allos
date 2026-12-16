"""Retrieve count summaries and transcript models from AnnData."""

from pathlib import Path

import pandas as pd
from anndata import AnnData

from ._usage import usage as _usage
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


def isoform_usage(
    adata: AnnData,
    gene: str,
    groupby: str | None = None,
    *,
    replicate: str | None = None,
    transcripts=None,
    top_n: int | None = None,
    groups=None,
    layer: str = "counts",
) -> pd.DataFrame:
    """Return transcript counts, gene totals and isoform usage (PSI) for one gene.

    Parameters
    ----------
    adata
        AnnData with transcript IDs in var_names and gene symbols in var["gene_symbol"].
        No GTF is required. The input is unchanged.
    gene
        Gene symbol, or a stable ID from var["gene_id"].
    groupby
        Column in obs. Omit for one result per cell or spot. Within each group,
        sum counts before dividing, so observations with more gene counts carry
        more weight. Observations missing the grouping label are excluded.
    replicate
        Second obs column, such as a sample or donor. Requires groupby. Only
        observed pairs with both labels present are returned.
    transcripts
        Exact transcript ID or IDs in the requested order. Overrides top_n.
    top_n
        Return all measured transcripts by default. Set to 2 for the default
        plot selection. Rank by mean PSI over covered groups (before splitting
        by replicate) or covered observations if groupby is omitted.
    groups
        Group label or ordered subset of labels from obs[groupby].
    layer
        Layer of unnormalised whole counts. Never falls back to X.

    Returns
    -------
    pandas.DataFrame
        One row per selected transcript and observation (obs_name), group or
        group–replicate pair. Grouping columns retain their names. gene_symbol,
        transcript_id, transcript_count, gene_count and psi describe each row.
        PSI is transcript_count / gene_count on a 0–1 scale. The denominator
        includes every measured transcript for the gene, even if hidden or
        lacking a model. Zero gene counts give NaN.
    """
    if replicate is not None and (groupby is None or groupby == replicate):
        raise ValueError("replicate requires a distinct groupby column.")
    reserved = {"gene_symbol", "transcript_id", "transcript_count", "gene_count", "psi"}
    for key in (groupby, replicate):
        if key in reserved:
            raise ValueError(f"Rename obs[{key!r}] to avoid a usage column name conflict.")
    result = _usage(
        adata, gene, groupby, top_n=top_n, transcripts=transcripts, groups=groups, layer=layer
    )
    return result.table(adata, groupby, replicate)
