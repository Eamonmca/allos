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


def detected(adata, groupby, groups, min_counts, layer):
    """Return one sparse row per group with the exact detected transcript columns."""
    if (
        isinstance(min_counts, bool)
        or not isinstance(min_counts, (int, np.integer))
        or min_counts < 1
    ):
        raise ValueError("min_counts must be a positive integer.")
    labels, codes = group_index(adata, groupby, groups)
    counts = _counts(adata, layer)
    pooled = _membership(codes, len(labels)).T.tocsr() @ counts
    return labels, (pooled >= min_counts).tocsr()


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
        obs["unassigned_counts"] = _genes.row_totals(extra)
        total = obs["total_counts"].astype(float) + obs["unassigned_counts"]
        obs["pct_counts_assigned"] = 100.0 * obs["total_counts"] / total.where(total > 0)
    if observations_only:
        return obs
    var = pd.DataFrame(index=adata.var_names)
    var["total_counts"] = np.asarray(counts.sum(axis=0)).ravel()
    var["n_cells_by_counts"] = cells
    var["mean_counts"] = var["total_counts"] / adata.n_obs
    if MODELS in adata.varm:
        var["transcript_length"], var["transcript_biotype"] = annotations(adata)
    return obs, var
