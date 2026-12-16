"""Count summaries shared by isoform plots. No transcript models are required."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import sparse

from ..io._core import _check_counts
from ..transcript_data import _check_locus


def _dense(matrix):
    return matrix.toarray() if sparse.issparse(matrix) else np.asarray(matrix)


def _ratio(values, totals):
    den = totals[:, None]
    return np.divide(values, den, out=np.full(values.shape, np.nan), where=den > 0)


def _pool(values, totals, codes, size):
    """Sum observations by bin before division. A code of -1 excludes a row."""
    rows = np.flatnonzero(codes >= 0)
    bins = sparse.csr_matrix((np.ones(len(rows)), (codes[rows], rows)), shape=(size, len(codes)))
    return _ratio(_dense(bins @ values), bins @ totals)


@dataclass
class Usage:
    """Displayed transcript rows by group, with cell counts for further summaries."""

    ids: list[str]
    groups: list
    psi: np.ndarray
    other: np.ndarray | None
    codes: np.ndarray
    counts: np.ndarray
    totals: np.ndarray
    measured: pd.Index

    def cp10k(self, matrix):
        """Average per-observation normalised expression, ignoring empty libraries."""
        if matrix.shape[1] == len(self.measured):
            raise ValueError("The expression band requires full-library counts.")
        _check_counts(matrix)
        library = np.asarray(matrix.sum(axis=1, dtype=float)).ravel()
        keep = (library > 0) & (self.codes >= 0)
        values = 1e4 * self.totals[keep] / library[keep]
        return _pool(values[:, None], np.ones(len(values)), self.codes[keep], len(self.groups))[
            :, 0
        ]

    def prevalence(self, threshold):
        """Fraction of all cells in a group with per-cell PSI above the threshold."""
        if not 0 <= threshold <= 1:
            raise ValueError("threshold must be between 0 and 1.")
        above = _ratio(self.counts, self.totals) > threshold
        return _pool(above, np.ones(len(self.codes)), self.codes, len(self.groups)).T

    def replicates(self, adata, replicate):
        """Pool each donor separately. Missing labels do not define a donor."""
        labels = adata.obs[replicate]
        valid = (self.codes >= 0) & labels.notna().to_numpy()
        if not valid.any():
            raise ValueError(f"No observed replicates in obs[{replicate!r}] for these groups.")
        donors, names = pd.factorize(labels[valid], sort=False)
        n = len(self.groups)
        pairs = donors * n + self.codes[valid]
        psi = _pool(self.counts[valid], self.totals[valid], pairs, len(names) * n)
        return {
            name: block.T for name, block in zip(names, psi.reshape(len(names), n, -1), strict=True)
        }


def _select(labels, requested, key):
    if requested is None:
        return labels
    selection = pd.Index([requested] if pd.api.types.is_scalar(requested) else requested)
    if selection.empty or not selection.is_unique:
        raise ValueError(f"{key} must be nonempty and unique.")
    missing = selection[~selection.isin(labels)]
    if len(missing):
        raise ValueError(f"Unknown {key}: {missing.tolist()}")
    return selection


def _gene_mask(adata, gene):
    if not adata.var_names.is_unique or "gene_symbol" not in adata.var:
        raise ValueError("Expected unique transcript IDs and var['gene_symbol'].")
    symbols = adata.var["gene_symbol"]
    mask = symbols.eq(gene).fillna(False)
    if "gene_id" in adata.var:
        if mask.any():
            _check_locus(adata.var.loc[mask, "gene_id"], gene)
        elif gene:
            mask = adata.var["gene_id"].eq(gene).fillna(False)
            if symbols[mask].nunique() > 1:
                raise ValueError(f"Multiple gene symbols for {gene!r}.")
    if not mask.any():
        raise ValueError(f"Unknown gene {gene!r}.")
    return mask.to_numpy(dtype=bool)


def usage(adata, gene, groupby, *, top_n=2, transcripts=None, groups=None, layer="counts") -> Usage:
    """Pool all measured isoforms of the gene, then select which rows to show."""
    labels = adata.obs[groupby]
    if isinstance(labels.dtype, pd.CategoricalDtype):
        observed = labels.cat.remove_unused_categories().cat.categories
    else:
        observed = pd.Index(labels.dropna().unique())
    if observed.empty:
        raise ValueError(f"No observed groups in obs[{groupby!r}].")
    groups = _select(observed, groups, "groups")
    codes = groups.get_indexer(labels)

    mask = _gene_mask(adata, gene)
    ids = adata.var_names[mask]
    if layer not in adata.layers:
        raise ValueError(f"Missing counts layer {layer!r}.")
    counts = adata.layers[layer][:, mask]
    _check_counts(counts)
    counts = counts.astype(float, copy=False)
    totals = np.asarray(counts.sum(axis=1)).ravel()
    psi = _pool(counts, totals, codes, len(groups))

    shown = _select(ids, transcripts, "transcripts")
    if transcripts is None and top_n is not None:
        if isinstance(top_n, bool) or not isinstance(top_n, (int, np.integer)) or top_n <= 0:
            raise ValueError("top_n must be a positive integer or None.")
        if top_n < len(ids):
            covered = np.isfinite(psi[:, 0])
            scores = psi[covered].mean(axis=0) if covered.any() else np.zeros(len(ids))
            shown = ids[np.argsort(-scores, kind="stable")[:top_n]]

    idx = ids.get_indexer(shown)
    other = psi[:, ~ids.isin(shown)].sum(axis=1) if len(shown) < len(ids) else None
    return Usage(
        shown.tolist(),
        groups.tolist(),
        psi[:, idx].T,
        other,
        codes,
        _dense(counts[:, idx]),
        totals,
        ids,
    )
