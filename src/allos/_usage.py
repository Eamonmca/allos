"""One-gene count summaries for both public tables and plotting."""

from dataclasses import dataclass
from functools import cached_property

import numpy as np
import pandas as pd
from scipy import sparse

from .io._core import _check_counts
from .transcript_data import _check_locus


def _dense(matrix):
    return matrix.toarray() if sparse.issparse(matrix) else np.asarray(matrix)


def _ratio(values, totals):
    den = totals[:, None]
    return np.divide(values, den, out=np.full(values.shape, np.nan), where=den > 0)


def _pool(values, totals, codes, size):
    """Sum numerators and denominators separately. A code of -1 excludes a row."""
    rows = np.flatnonzero(codes >= 0)
    weights = np.ones(len(rows), dtype=np.int64)
    bins = sparse.csr_matrix((weights, (codes[rows], rows)), shape=(size, len(codes)))
    return _dense(bins @ values), bins @ totals


@dataclass
class Usage:
    """Keep the original gene totals even when selecting a subset of transcripts."""

    ids: list[str]
    groups: list
    codes: np.ndarray
    measured: pd.Index
    values: np.ndarray | sparse.spmatrix | sparse.sparray
    totals: np.ndarray
    pooled: np.ndarray
    gene_counts: np.ndarray

    @cached_property
    def counts(self):
        """Only densify the selected columns when a plot needs individual values."""
        return _dense(self.values)

    @cached_property
    def psi(self):
        return _ratio(self.pooled, self.gene_counts).T

    @property
    def other(self):
        if len(self.ids) == len(self.measured):
            return None
        remaining = self.gene_counts - self.pooled.sum(axis=1)
        return _ratio(remaining[:, None], self.gene_counts)[:, 0]

    def cp10k(self, matrix):
        """Average per-observation normalised expression, ignoring empty libraries."""
        if matrix.shape[1] == len(self.measured):
            raise ValueError("The expression band requires full-library counts.")
        _check_counts(matrix)
        library = np.asarray(matrix.sum(axis=1, dtype=float)).ravel()
        keep = (library > 0) & (self.codes >= 0)
        values = 1e4 * self.totals[keep] / library[keep]
        sums = _pool(values[:, None], np.ones(len(values)), self.codes[keep], len(self.groups))
        return _ratio(*sums)[:, 0]

    def prevalence(self, threshold):
        """Fraction of all cells in a group with per-cell PSI above the threshold."""
        if not 0 <= threshold <= 1:
            raise ValueError("threshold must be between 0 and 1.")
        above = _ratio(self.counts, self.totals) > threshold
        sums = _pool(above, np.ones(len(self.codes)), self.codes, len(self.groups))
        return _ratio(*sums).T

    def _by_replicate(self, adata, replicate):
        """Pool only observed pairs, keeping zero coverage distinct from an absent pair."""
        labels = adata.obs[replicate]
        valid = (self.codes >= 0) & labels.notna().to_numpy()
        if not valid.any():
            raise ValueError(f"No observed replicates in obs[{replicate!r}] for these groups.")
        donors, names = pd.factorize(labels[valid], sort=False)
        pairs, codes = np.unique(self.codes[valid] * len(names) + donors, return_inverse=True)
        groups, samples = np.divmod(pairs, len(names))
        counts, totals = _pool(self.values[valid], self.totals[valid], codes, len(pairs))
        return groups, samples, names, counts, totals

    def replicates(self, adata, replicate):
        """Expand observed pairs onto the common group axis for plotting."""
        groups, samples, names, counts, totals = self._by_replicate(adata, replicate)
        psi = np.full((len(names), len(self.groups), len(self.ids)), np.nan)
        psi[samples, groups] = _ratio(counts, totals)
        return {name: block.T for name, block in zip(names, psi, strict=True)}

    def table(self, adata, groupby, replicate):
        """Make long-form rows without silently overwriting observation labels."""
        if replicate is None:
            labels = {groupby if groupby is not None else "obs_name": pd.Index(self.groups)}
            counts, totals, psi = self.pooled, self.gene_counts, self.psi.T
        else:
            groups, samples, names, counts, totals = self._by_replicate(adata, replicate)
            labels = {groupby: pd.Index(self.groups).take(groups), replicate: names.take(samples)}
            psi = _ratio(counts, totals)
        n = len(self.ids)
        return pd.DataFrame(
            {
                **{key: index.repeat(n) for key, index in labels.items()},
                "gene_symbol": adata.var.at[self.ids[0], "gene_symbol"],
                "transcript_id": np.tile(np.asarray(self.ids, dtype=object), len(totals)),
                "transcript_count": counts.ravel(),
                "gene_count": totals.repeat(n),
                "psi": psi.ravel(),
            }
        )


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
    if not isinstance(gene, str) or not gene.strip():
        raise ValueError("Provide one gene symbol or stable gene ID.")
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
    if symbols[mask].isna().any() or not all(
        isinstance(s, str) and s.strip() for s in symbols[mask]
    ):
        raise ValueError("Every measured transcript needs a nonempty gene_symbol.")
    return mask.to_numpy(dtype=bool)


def _groups(adata, groupby, groups):
    if groupby is None:
        if groups is not None:
            raise ValueError("groups requires groupby.")
        if not adata.obs_names.is_unique:
            raise ValueError("Per-observation usage requires unique obs_names.")
        return adata.obs_names, np.arange(adata.n_obs)
    labels = adata.obs[groupby]
    if isinstance(labels.dtype, pd.CategoricalDtype):
        observed = labels.cat.remove_unused_categories().cat.categories
    else:
        observed = pd.Index(labels.dropna().unique())
    if observed.empty:
        raise ValueError(f"No observed groups in obs[{groupby!r}].")
    groups = _select(observed, groups, "groups")
    return groups, groups.get_indexer(labels)


def usage(adata, gene, groupby, *, top_n=2, transcripts=None, groups=None, layer="counts") -> Usage:
    """Pool all measured isoforms of the gene, then select which rows to show."""
    groups, codes = _groups(adata, groupby, groups)
    mask = _gene_mask(adata, gene)
    ids = adata.var_names[mask]
    # Some AnnData versions expose X as layers[None]. Only named layers hold counts.
    if not isinstance(layer, str) or layer not in adata.layers:
        raise ValueError(f"Missing counts layer {layer!r}.")
    counts = adata.layers[layer][:, mask]
    _check_counts(counts)
    if counts.sum(dtype=np.float64) >= 2**63:
        raise ValueError("Gene counts exceed the supported int64 range.")
    counts = counts.astype(np.int64, copy=False)
    totals = np.asarray(counts.sum(axis=1)).ravel()
    if groupby is None:
        pooled, gene_counts = counts, totals
    else:
        pooled, gene_counts = _pool(counts, totals, codes, len(groups))

    shown = _select(ids, transcripts, "transcripts")
    if transcripts is None and top_n is not None:
        if isinstance(top_n, bool) or not isinstance(top_n, (int, np.integer)) or top_n <= 0:
            raise ValueError("top_n must be a positive integer or None.")
        if top_n < len(ids):
            # Summing fractions gives the same ranking as averaging over covered rows.
            weights = np.divide(1.0, gene_counts, out=np.zeros(len(groups)), where=gene_counts > 0)
            scores = pooled.T @ weights
            shown = ids[np.argsort(-scores, kind="stable")[:top_n]]

    idx = ids.get_indexer(shown)
    values = counts[:, idx]
    return Usage(
        shown.tolist(),
        groups.tolist(),
        codes,
        ids,
        values,
        totals,
        _dense(values) if groupby is None else pooled[:, idx],
        gene_counts,
    )
