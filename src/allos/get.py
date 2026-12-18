"""Retrieve count summaries and transcript models from AnnData."""

from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pandas as pd
from anndata import AnnData

from . import _features, _genes, _qc
from ._aggregate import pseudobulk as pseudobulk
from ._coverage import coverage as coverage
from ._events import transcript_events as transcript_events
from ._features import project_counts as project_counts
from ._proteins import protein_features as protein_features
from ._proteins import proteins as proteins
from ._similarity import isoform_similarity as isoform_similarity
from ._switch_events import switch_events as switch_events
from ._switch_results import switch_matrix as switch_matrix
from ._usage import usage as _usage
from .transcript_data import TranscriptData


def transcripts(
    adata: AnnData, *, gene: str | None = None, reference_fasta: str | Path | None = None
) -> TranscriptData:
    """Retrieve annotated models, optionally restricted to a symbol or stable ID.

    The result contains only measured transcripts with matching structures.
    Use the complete count matrix to calculate gene totals or transcript usage.
    A FASTA supplied for sequence queries remains external to AnnData.
    """
    table, matched = _genes.checked_models(adata)
    meta = adata.uns["allos"]
    if gene is not None:
        matched &= _genes.gene_mask(adata, gene, models=table)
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
        Gene symbol, or a stable ID from var["gene_id"] or attached models.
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


def gene_expression(
    adata: AnnData,
    gene: str,
    groupby: str,
    *,
    groups=None,
    layer: str = "counts",
    unit: str = "counts",
    library_key: str | None = None,
) -> pd.DataFrame:
    """Summarise expression of one gene across the same groups as isoform_usage.

    All measured transcripts of the gene contribute to each observation's total.
    Group labels follow the observed category order or first appearance. Supply
    groups for an ordered subset. Missing group labels are excluded.

    Use unit="counts" to average raw gene counts over all observations in a group,
    including zeros. With unit="cp10k", each observation is scaled to 10,000
    assigned counts before averaging over nonempty libraries. Use a full count
    layer or pass the name of an obs column of full-library totals as
    library_key when working with a subset of transcripts.

    Returns
    -------
    pandas.DataFrame
        Indexed by group. The mean column uses the chosen unit. The detected
        fraction includes every observation with positive gene counts in its
        numerator. The count column sums raw gene counts. The cells column
        gives the number of observations, including empty libraries. For spatial
        or bulk data, observations are spots or samples.
    """
    if not isinstance(groupby, str) or groupby not in adata.obs:
        raise ValueError("groupby must name an obs column.")
    if not isinstance(unit, str) or unit.lower() not in ("counts", "cp10k"):
        raise ValueError("unit must be 'counts' or 'cp10k'.")
    if library_key is not None and unit.lower() != "cp10k":
        raise ValueError("library_key requires unit='cp10k'.")
    data = _usage(adata, gene, groupby, groups=groups, layer=layer, top_n=None)
    valid = data.codes >= 0
    cells = np.bincount(data.codes[valid])
    detected = np.bincount(data.codes[valid & (data.totals > 0)], minlength=len(cells))
    mean = (
        data.cp10k(adata.layers[layer], obs=adata.obs, library_key=library_key)
        if unit.lower() == "cp10k"
        else data.gene_counts / cells
    )
    index = pd.Index(data.groups, name=groupby, dtype=adata.obs[groupby].dtype)
    return pd.DataFrame(
        dict(mean=mean, detected=detected / cells, count=data.gene_counts, cells=cells),
        index=index,
    )


def gene_counts(
    adata: AnnData, *, layer: str = "counts", include_unassigned: bool = False
) -> AnnData:
    """Sum transcript counts into a new gene-level AnnData.

    Parameters
    ----------
    adata
        Transcript counts with gene symbols in var["gene_symbol"]. Optional
        gene IDs in var["gene_id"] or attached models distinguish shared symbols.
    layer
        Named layer of unnormalised whole counts. X is never used.
    include_unassigned
        Add gene-labelled counts from obsm["unassigned"] for the measured
        genes. Requires a labelled DataFrame or matching uns["unassigned_genes"].
        Counts outside the measured genes are excluded with a warning.

    Returns
    -------
    anndata.AnnData
        Independent integer CSR matrices in X and layers["counts"]. Genes follow
        first appearance. Their names are symbols, or stable IDs for shared
        symbols. Observation metadata, embeddings and spatial coordinates are
        copied. The default counts match the denominators of isoform_usage.
    """
    if not isinstance(include_unassigned, (bool, np.bool_)):
        raise TypeError("include_unassigned must be True or False.")
    codes, var = _genes.gene_map(adata)
    counts = _genes.aggregate(_genes.count_layer(adata, layer), codes, len(var))
    if include_unassigned:
        counts = counts + _genes.unassigned_counts(adata, var)
        if (counts.data < 0).any():
            raise ValueError("Combined counts exceed the supported int64 range.")
    return _features.count_result(
        adata,
        counts,
        var,
        feature_type="gene",
        source_layer=layer,
        include_unassigned=include_unassigned,
    )


def isoforms_per_gene(
    adata: AnnData,
    groupby: str | None = None,
    *,
    groups=None,
    min_counts: int = 1,
    layer: str = "counts",
) -> pd.DataFrame:
    """Count distinct detected transcripts per gene in each group.

    Sum raw counts in layer by the obs column groupby, then count each
    transcript reaching min_counts in the group. Omit groupby to pool all
    observations into one column named "All". Use groups to select or
    reorder labels. Unmodelled transcripts count and exact IDs are preserved.

    Returns a sparse pandas DataFrame with the same gene index as gene_counts.
    Genes without detected transcripts are retained with zero counts.
    """
    names, labels, result = _qc.isoforms_per_gene(adata, groupby, groups, min_counts, layer)
    return pd.DataFrame.sparse.from_spmatrix(result.T, index=names, columns=labels)


def qc_summary(
    adata: AnnData, groupby: str | None = None, *, groups=None, layer: str = "counts"
) -> pd.DataFrame:
    """Summarise the measured panel or library, optionally split by sample.

    Each row reports the number of cells or spots, total assigned counts,
    median assigned counts per observation, distinct detected transcripts,
    genes and genes with multiple isoforms after pooling. If gene-labelled
    unassigned counts are available, the assignment percentage uses the
    pooled assigned and unassigned totals. Groups with missing labels are
    excluded when grouping. Use groups to select and order the rows.
    """
    return _qc.summary(adata, layer, groupby, groups)


def compare_qc(
    datasets: Mapping[str, AnnData] | AnnData,
    groupby: str | None = None,
    *,
    layer: str = "counts",
    min_counts: int | None = None,
    min_transcripts: int | None = None,
) -> pd.DataFrame:
    """Compare two or more named transcript datasets without merging matrices.

    Supply a mapping of dataset names to transcript AnnData objects or a
    single AnnData and an obs column in groupby. Missing group labels are
    excluded. Return medians and 25th and 75th percentiles over cells or spots,
    including those with zero assigned counts. Assignment, when available, is
    calculated over pooled counts. pct_empty refers to zero assigned counts.
    Pass either or both inclusive limits to preview retention of observations
    and assigned counts with the same rules as pp.filter_cells. A percentage
    with no denominator is missing. Compare like panels and observation units.
    """
    from ._comparison import compare_qc as compare

    return compare(
        datasets,
        groupby=groupby,
        layer=layer,
        min_counts=min_counts,
        min_transcripts=min_transcripts,
    )


def compare_gene_counts(
    adata: AnnData,
    other: AnnData,
    *,
    layer: str = "counts",
    other_layer: str = "counts",
    scale: str = "counts",
) -> pd.DataFrame:
    """Compare pooled counts for gene keys shared by two AnnData objects.

    Each input may hold transcripts or the gene-level output of gene_counts.
    Rows follow the first input. counts_a and counts_b are always raw totals.
    With scale="cpm", add cpm_a and cpm_b by dividing each library by its own
    total over shared genes and multiplying by one million. Both totals must
    be positive. Using the selected scale, log_mean is the mean of the natural
    log1p values and log_difference is log1p(B) minus log1p(A). All shared
    genes are retained, including zeros. Scaling does not match cell types.
    """
    from ._comparison import compare_gene_counts as compare

    return compare(adata, other, layer=layer, other_layer=other_layer, scale=scale)
