"""Transfer cell annotations, attach transcript structures and check counts."""

from numbers import Integral, Real
from pathlib import Path
from warnings import warn

import numpy as np
import pandas as pd
from anndata import AnnData

from . import _genes, _qc
from ._proteins import PROTEINS
from ._proteins import annotate_proteins as annotate_proteins
from ._transfer import transfer_obs as transfer_obs
from ._transfer import transfer_obsm as transfer_obsm
from .transcript_data import COORDINATES, MODELS, SCHEMA, TranscriptData


def annotate_transcripts(
    adata: AnnData, transcripts: TranscriptData | str | Path, *, overwrite: bool = False
) -> None:
    """Attach GTF structures to an AnnData in place, matching exact transcript IDs.

    Pass a GTF path or reuse a reference returned by ``al.io.read_gtf``.
    Missing structures never remove count columns. Partial coverage raises
    a warning, and no overlap or contradictory assignments raise an error.
    Use ``overwrite=True`` to replace an existing annotation.

    Replacing the models clears protein links. Reattach them after checking the new reference.
    Structures follow transcript slicing in ``.varm["allos_transcripts"]``.
    Only the schema, coordinate convention and GTF checksum go into
    ``.uns["allos"]``. No FASTA or local paths are needed to reopen them.
    """
    if adata.is_view:
        raise ValueError("Annotate an independent AnnData. Use .copy() on this view first.")
    _genes.check_features(adata)
    if not adata.var_names.is_unique:
        raise ValueError("Transcript IDs must be unique.")
    if (
        "gene_symbol" not in adata.var
        or adata.var["gene_symbol"].isna().any()
        or not all(isinstance(s, str) and s.strip() for s in adata.var["gene_symbol"])
    ):
        raise ValueError("Every transcript needs a nonempty var['gene_symbol'].")
    meta = adata.uns.get("allos", {})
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
    if PROTEINS in adata.varm:
        warn("Replacing transcript models clears attached protein annotations.", stacklevel=2)
        del adata.varm[PROTEINS]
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
        spots) and mean_counts across all observations including zeros.
        gene_counts is the pooled assigned gene total. pct_gene_counts
        is the transcript share (0–100), undefined at zero gene counts. An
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


def _filter(adata, layer, preview, axis, rules):
    """Use one measured table for all requested gates. Never filter sequentially here."""
    if not isinstance(preview, bool):
        raise TypeError("preview must be True or False.")
    rules = {key: pair for key, pair in rules.items() if pair[1] is not None}
    if not rules:
        raise ValueError("Provide at least one filter threshold.")
    for key, (_, value) in rules.items():
        percent = key.startswith("min_pct_")
        if isinstance(value, bool) or not isinstance(value, Real if percent else Integral):
            raise TypeError(f"{key} requires a {'percentage' if percent else 'whole number'}.")
        if value < 0 or (percent and not value <= 100):
            raise ValueError(f"{key} must be {'in [0, 100]' if percent else 'nonnegative'}.")
        low = key.replace("max_", "min_")
        if low in rules and value < rules[low][1]:
            raise ValueError(f"{key} is below {low}.")

    if axis == "cells":
        table = _qc.metrics(adata, layer, observations_only=True)
    elif axis == "genes":
        table, codes = _qc.feature_metrics(adata, layer, by_gene=True)
    else:
        table = _qc.feature_metrics(adata, layer)
    keep = np.ones(len(table), dtype=bool)
    for key, (metric, threshold) in rules.items():
        if metric not in table:
            raise ValueError(f"{key} requires gene-labelled counts in obsm['unassigned'].")
        values = table[metric]
        passed = values.le(threshold) if key.startswith("max_") else values.ge(threshold)
        keep &= passed.to_numpy(dtype=bool)
        if preview:
            table[f"pass_{key}"] = passed
    if preview:
        table["keep"] = keep
        return table
    if not keep.any():
        raise ValueError(f"No {axis} pass the filters. Inspect the thresholds with preview=True.")
    if axis == "cells":
        result = adata[keep, :].copy()
    else:
        mask = keep[codes] if axis == "genes" else keep
        result = adata[:, mask].copy()
        _genes.retain_metadata(adata, result, mask)
        if "pseudobulk" in result.uns.get("allos", {}):
            result.obs["psbulk_counts"] = _genes.row_totals(result.layers["counts"])
    if "allos_total_counts" in adata.obs or "allos_total_counts" in adata.var:
        calculate_qc_metrics(result, layer=layer, inplace=True)
    return result


def filter_cells(
    adata: AnnData,
    *,
    min_counts: int | None = None,
    max_counts: int | None = None,
    min_genes: int | None = None,
    max_genes: int | None = None,
    min_transcripts: int | None = None,
    max_transcripts: int | None = None,
    min_pct_assigned: float | None = None,
    layer: str = "counts",
    preview: bool = False,
) -> AnnData | pd.DataFrame:
    """Keep cells or spots meeting every supplied inclusive limit.

    Counts are those assigned to transcripts in the named raw layer. Genes and
    transcripts count distinct detections (>0). min_pct_assigned is on a 0–100
    scale and needs gene-labelled unassigned counts. An undefined percentage
    fails that test. Use preview=True for each rule and the combined keep mask.
    Otherwise return a filtered copy and refresh any previously stored Allos QC.
    """
    return _filter(
        adata,
        layer,
        preview,
        "cells",
        {
            "min_counts": ("total_counts", min_counts),
            "max_counts": ("total_counts", max_counts),
            "min_genes": ("n_genes_by_counts", min_genes),
            "max_genes": ("n_genes_by_counts", max_genes),
            "min_transcripts": ("n_transcripts_by_counts", min_transcripts),
            "max_transcripts": ("n_transcripts_by_counts", max_transcripts),
            "min_pct_assigned": ("pct_counts_assigned", min_pct_assigned),
        },
    )


def filter_genes(
    adata: AnnData,
    *,
    min_counts: int | None = None,
    min_cells: int | None = None,
    min_isoforms: int | None = None,
    layer: str = "counts",
    preview: bool = False,
) -> AnnData | pd.DataFrame:
    """Select whole genes, preserving every measured transcript of each retained gene.

    Require inclusive minima for pooled assigned counts, distinct cells or
    spots with counts, and distinct detected isoforms. Each cell counts once
    per gene even when it expresses several isoforms. Use preview=True for
    one row per gene with a keep mask, or get an independent transcript AnnData.
    """
    return _filter(
        adata,
        layer,
        preview,
        "genes",
        {
            "min_counts": ("total_counts", min_counts),
            "min_cells": ("n_cells_by_counts", min_cells),
            "min_isoforms": ("n_isoforms_by_counts", min_isoforms),
        },
    )


def filter_transcripts(
    adata: AnnData,
    *,
    min_counts: int | None = None,
    min_cells: int | None = None,
    min_gene_counts: int | None = None,
    min_pct_gene: float | None = None,
    layer: str = "counts",
    preview: bool = False,
) -> AnnData | pd.DataFrame:
    """Keep transcripts meeting all specified inclusive support thresholds.

    min_counts and min_cells apply to each transcript. min_gene_counts applies
    to its gene. min_pct_gene (0–100) uses pooled transcript counts divided by
    all assigned counts for that gene before this call. Uncovered genes have
    undefined percentages and fail a percentage gate. Rare group-specific
    isoforms can have low pooled usage. Check preview=True before applying.

    Return a filtered copy by default. Removing isoforms changes subsequent
    gene counts and PSI denominators. Use filter_genes to keep complete genes.
    """
    return _filter(
        adata,
        layer,
        preview,
        "transcripts",
        {
            "min_counts": ("total_counts", min_counts),
            "min_cells": ("n_cells_by_counts", min_cells),
            "min_gene_counts": ("gene_counts", min_gene_counts),
            "min_pct_gene": ("pct_gene_counts", min_pct_gene),
        },
    )
