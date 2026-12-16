"""Annotate transcript structures and calculate count diagnostics."""

from pathlib import Path
from warnings import warn

import pandas as pd
from anndata import AnnData

from . import _qc
from .transcript_data import COORDINATES, MODELS, SCHEMA, TranscriptData


def annotate_transcripts(
    adata: AnnData, transcripts: TranscriptData | str | Path, *, overwrite: bool = False
) -> None:
    """Attach GTF structures to an AnnData in place, matching exact transcript IDs.

    Pass a GTF path or reuse a reference returned by ``al.io.read_gtf``.
    Missing structures never remove count columns. Partial coverage raises
    a warning, and no overlap or contradictory assignments raise an error.
    Use ``overwrite=True`` to replace an existing annotation.

    Structures follow transcript slicing in ``.varm["allos_transcripts"]``.
    Only the schema, coordinate convention and GTF checksum go into
    ``.uns["allos"]``. No FASTA or local paths are needed to reopen them.
    """
    if adata.is_view:
        raise ValueError("Annotate an independent AnnData. Use .copy() on this view first.")
    if not adata.var_names.is_unique:
        raise ValueError("Transcript IDs must be unique.")
    if (
        "gene_symbol" not in adata.var
        or adata.var["gene_symbol"].isna().any()
        or not all(isinstance(s, str) and s.strip() for s in adata.var["gene_symbol"])
    ):
        raise ValueError("Every transcript needs a nonempty var['gene_symbol'].")
    meta = adata.uns.get("allos", {})
    if not isinstance(meta, dict):
        raise ValueError("Expected uns['allos'] to be a metadata dictionary.")
    legacy = "_transcript_gtf" in adata.uns
    if not overwrite and (MODELS in adata.varm or "gtf_sha256" in meta or legacy):
        raise ValueError("Transcript models already attached. Use overwrite=True to replace them.")

    td = transcripts if isinstance(transcripts, TranscriptData) else TranscriptData(transcripts)
    ids = adata.var_names[adata.var_names.isin(td._table.index)]
    if not len(ids):
        raise ValueError(
            "No matching transcript IDs in the GTF. Check version suffixes and reference."
        )
    matched = td._table.loc[ids].copy()
    for col in ("gene_symbol", "gene_id"):
        if col not in adata.var:
            continue
        observed = adata.var.loc[ids, col].astype(object).fillna("")
        annotated = matched[col]
        conflict = observed.ne("") & annotated.ne("") & observed.ne(annotated)
        if conflict.any():
            raise ValueError(f"Conflicting {col} for transcript {ids[conflict][0]!r}.")
        if col == "gene_id":
            matched[col] = annotated.mask(annotated.eq(""), observed)

    # Keep one aligned row per measured transcript, including unmodelled ones.
    matched = matched.drop(columns="gene_symbol")
    matched.insert(0, "reference_id", ids)
    table = matched.reindex(adata.var_names, fill_value="")
    if len(ids) != adata.n_vars:
        warn(
            f"Matched {len(ids)} of {adata.n_vars} transcripts. "
            "Unmatched transcripts retain all their counts but have no structure.",
            stacklevel=2,
        )
    adata.varm[MODELS] = table
    adata.uns["allos"] = {
        **meta,
        "schema": SCHEMA,
        "coordinates": COORDINATES,
        "gtf_sha256": td.gtf_sha256,
    }
    if legacy:
        for key in ("transcript_data", "_transcript_gtf", "_transcript_fasta"):
            adata.uns.pop(key, None)


def calculate_qc_metrics(
    adata: AnnData, *, layer: str = "counts", inplace: bool = False
) -> tuple[pd.DataFrame, pd.DataFrame] | None:
    """Summarise transcript counts per observation and per transcript.

    Parameters
    ----------
    adata
        Transcript-level AnnData. Each transcript needs a gene symbol.
    layer
        Named raw count layer. Only counts assigned to transcripts contribute
        to detection and gene totals. Counts in X are never used.
    inplace
        By default return two DataFrames without changing adata. Set True to
        write columns to obs and var with an allos_ prefix and return None.
        Repeating this call updates the Allos QC columns.

    Returns
    -------
    tuple of pandas.DataFrame or None
        Observation metrics include total_counts, n_transcripts_by_counts,
        n_genes_by_counts and n_genes_multi_isoform (at least two detected
        transcripts). Gene-labelled unassigned counts add unassigned_counts
        and pct_counts_assigned, which is undefined for an empty observation.

        Transcript metrics include total_counts, n_cells_by_counts (cells or
        spots) and mean_counts across all observations including zeros. An
        attached GTF adds transcript_length in spliced bases and
        transcript_biotype. Unmatched transcripts have missing length and
        biotype "No model".
    """
    if not isinstance(inplace, bool):
        raise TypeError("inplace must be True or False.")
    if inplace and adata.is_view:
        raise ValueError("Use .copy() before writing QC metrics to an AnnData view.")
    obs, var = _qc.metrics(adata, layer)
    if not inplace:
        return obs, var
    for target, metrics, optional in (
        (adata.obs, obs, ("unassigned_counts", "pct_counts_assigned")),
        (adata.var, var, ("transcript_length", "transcript_biotype")),
    ):
        for key in optional:
            if key not in metrics and f"allos_{key}" in target:
                del target[f"allos_{key}"]
        for key in metrics:
            target[f"allos_{key}"] = metrics[key]
