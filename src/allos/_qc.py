"""Count diagnostics shared by tables and figures. No plotting dependencies."""

import numpy as np
import pandas as pd
from scipy import sparse

from . import _genes
from ._usage import _groups
from .io._core import _membership
from .transcript_data import MODELS, _length

_BLOCK_NNZ = 500_000


def group_index(adata, groupby, groups):
    """Pool an ungrouped dataset into one bin. Otherwise follow the isoform plots."""
    if groupby is not None:
        return _groups(adata, groupby, groups)
    if groups is not None:
        raise ValueError("groups requires groupby.")
    return pd.Index(["All"]), np.zeros(adata.n_obs, dtype=np.intp)


def _counts(adata, layer):
    return sparse.csr_matrix(_genes.count_layer(adata, layer))


def _check_min_counts(min_counts):
    if (
        isinstance(min_counts, bool)
        or not isinstance(min_counts, (int, np.integer))
        or min_counts < 1
    ):
        raise ValueError("min_counts must be a positive integer.")


def _totals(counts):
    return np.asarray(counts.sum(axis=0)).ravel()


def transcript_totals(adata, layer, min_counts=1):
    """Assigned counts per transcript, zero below the pooled detection threshold."""
    _check_min_counts(min_counts)
    totals = _totals(_genes.count_layer(adata, layer))
    totals[totals < min_counts] = 0
    return totals


def detected(adata, groupby, groups, min_counts, layer):
    """Return one sparse row per group with the exact detected transcript columns."""
    _check_min_counts(min_counts)
    labels, _, _, pooled = _pool_counts(adata, layer, groupby, groups)
    return labels, (pooled >= min_counts).tocsr()


def _pool_counts(adata, layer, groupby, groups):
    labels, codes = group_index(adata, groupby, groups)
    counts = _counts(adata, layer)
    bins = _membership(codes, len(labels)).T.tocsr()
    return labels, counts, bins, bins @ counts


def isoforms_per_gene(adata, groupby, groups, min_counts, layer):
    codes, genes = _genes.gene_map(adata)
    labels, present = detected(adata, groupby, groups, min_counts, layer)
    return genes.index, labels, _genes.aggregate(present, codes, len(genes))


def annotations(adata, *, lengths=True):
    """Use the same spliced lengths and exact transcript matches as TranscriptData."""
    table, matched = _genes.checked_models(adata)
    sizes = None
    if lengths:
        sizes = pd.Series(np.nan, index=adata.var_names)
        sizes.loc[matched] = table.loc[matched, "intervals"].map(_length).to_numpy()
    types = table["biotype"].astype(object).replace("", "Unknown").fillna("Unknown")
    return sizes, types.where(matched, "No model")


def _detections(counts, codes, n_genes, *, observations_only):
    """Bound intermediate detection matrices even for millions of cells."""
    projection = _membership(codes, n_genes)
    stats = np.empty((counts.shape[0], 3), dtype=np.int64)
    cells = None if observations_only else np.zeros(counts.shape[1], dtype=np.int64)
    start = 0
    while start < counts.shape[0]:
        # Use the CSR row pointers to target at most 500k stored counts per block.
        limit = int(counts.indptr[start]) + _BLOCK_NNZ
        end = max(start + 1, np.searchsorted(counts.indptr, limit, side="right") - 1)
        block = counts if start == 0 and end == counts.shape[0] else counts[start:end]
        present = block > 0
        by_gene = present @ projection
        stats[start:end, 0] = np.diff(present.indptr)
        stats[start:end, 1] = np.diff(by_gene.indptr)
        stats[start:end, 2] = np.diff((by_gene > 1).indptr)
        if cells is not None:
            cells += np.bincount(present.indices, minlength=counts.shape[1])
        start = end
    return stats, cells


def metrics(adata, layer, *, observations_only=False):
    """Count positive features, aggregating detections rather than read depth by gene."""
    codes, genes = _genes.gene_map(adata)
    counts = _counts(adata, layer)
    stats, cells = _detections(counts, codes, len(genes), observations_only=observations_only)
    obs = pd.DataFrame(
        stats,
        index=adata.obs_names,
        columns=["n_transcripts_by_counts", "n_genes_by_counts", "n_genes_multi_isoform"],
    )
    obs.insert(0, "total_counts", _genes.row_totals(counts))
    if "unassigned" in adata.obsm:
        extra = _genes.unassigned_counts(adata, genes)
        _assignment(obs, _genes.row_totals(extra))
    if observations_only:
        return obs
    return obs, _transcript_frame(adata, counts, cells, codes, genes, annotate=True)


def _transcript_frame(adata, counts, cells, codes, genes, *, annotate):
    var = pd.DataFrame(index=adata.var_names)
    totals = _totals(counts)
    var["total_counts"] = totals
    var["n_cells_by_counts"] = cells
    var["mean_counts"] = totals / adata.n_obs if adata.n_obs else np.nan
    gene_totals = _genes.pooled_gene_totals(totals, codes, len(genes))
    var["gene_counts"] = gene_totals[codes]
    var["pct_gene_counts"] = 100.0 * totals / var["gene_counts"].replace(0, np.nan)
    if annotate and MODELS in adata.varm:
        var["transcript_length"], var["transcript_biotype"] = annotations(adata)
    return var


def feature_metrics(adata, layer, *, by_gene=False, annotate=False):
    """Feature-only path avoids computing per-observation metrics or parsing unused models."""
    codes, genes = _genes.gene_map(adata)
    counts = _counts(adata, layer)
    if by_gene:
        isoforms = np.bincount(codes[_totals(counts) > 0], minlength=len(genes))
        counts = _genes.aggregate(counts, codes, len(genes))
    # A canonical matrix stores each coordinate at most once. Exclude stored zeros.
    cells = np.bincount(counts.indices[counts.data > 0], minlength=counts.shape[1])
    if by_gene:
        genes["total_counts"] = _totals(counts)
        genes["n_cells_by_counts"] = cells
        genes["n_isoforms_by_counts"] = isoforms
        return genes, codes
    return _transcript_frame(adata, counts, cells, codes, genes, annotate=annotate)


def summary(adata, layer, groupby, groups):
    """Pooled counts and distinct detections, with one row per observed group."""
    gene_codes, genes = _genes.gene_map(adata)
    labels, counts, bins, pooled = _pool_counts(adata, layer, groupby, groups)
    expressed = pooled > 0
    by_gene = _genes.aggregate(expressed, gene_codes, len(genes))
    result = pd.DataFrame(index=labels.rename(groupby))
    result["n_obs"] = np.diff(bins.indptr)
    result["total_counts"] = _genes.row_totals(pooled)
    depth = _genes.row_totals(counts)
    result["median_counts"] = [
        np.median(depth[bins.indices[i:j]]) if i < j else np.nan
        for i, j in zip(bins.indptr[:-1], bins.indptr[1:], strict=True)
    ]
    result["n_transcripts"] = np.diff(expressed.indptr)
    result["n_genes"] = np.diff(by_gene.indptr)
    result["n_genes_multi_isoform"] = np.diff((by_gene > 1).indptr)
    if "unassigned" in adata.obsm:
        extra = _genes.unassigned_counts(adata, genes)
        _assignment(result, bins @ _genes.row_totals(extra))
    return result


def _assignment(frame, unassigned):
    frame["unassigned_counts"] = unassigned
    total = frame["total_counts"].astype(float) + unassigned
    frame["pct_counts_assigned"] = 100.0 * frame["total_counts"] / total.where(total > 0)
