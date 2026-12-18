"""One-gene count summaries for both public tables and plotting."""

from dataclasses import dataclass
from functools import cached_property
from warnings import warn

import numpy as np
import pandas as pd
from scipy import sparse

from . import _aggregate
from ._genes import count_layer, gene_mask, row_totals
from .io._core import _check_counts


def _dense(matrix):
    return matrix.toarray() if sparse.issparse(matrix) else np.asarray(matrix)


def _ratio(values, totals):
    den = totals[:, None] if values.ndim == 2 else totals
    return np.divide(values, den, out=np.full(values.shape, np.nan), where=den > 0)


def _pool(values, totals, codes, size):
    """Sum numerators and denominators separately. A code of -1 excludes a row."""
    bins = _aggregate.bins(codes, size)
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

    def library_size(self, matrix, *, obs=None, library_key=None):
        """Validate full-library totals or derive them from an unfiltered count matrix."""
        single_gene = matrix.shape[1] == len(self.measured)
        if library_key is None and single_gene:
            raise ValueError("CP10k requires full-library counts.")
        _check_counts(matrix)
        assigned = row_totals(matrix)
        if library_key is None:
            return assigned
        if not isinstance(library_key, str) or obs is None or library_key not in obs:
            raise ValueError("Provide an obs column of full-library count totals.")
        values = obs[library_key]
        if values.dtype.kind not in "iuf":
            raise ValueError("Library totals must be numeric counts.")
        library = values.to_numpy(dtype=float, na_value=np.nan)
        if (
            not np.isfinite(library).all()
            or np.any(library < 0)
            or np.any(library != np.floor(library))
            or np.any(library < assigned)
        ):
            raise ValueError(
                "Library totals must be finite nonnegative whole numbers at least as large as "
                "the assigned counts."
            )
        if single_gene and np.array_equal(library, self.totals):
            raise ValueError(
                "Provide full-library counts. These totals match only the selected gene."
            )
        return library

    def cp10k(self, matrix, *, obs=None, library_key=None):
        """Average per-observation normalised expression, ignoring empty libraries."""
        library = self.library_size(matrix, obs=obs, library_key=library_key)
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
        groups, samples, names, codes = _aggregate.pairs(self.codes, labels)
        counts, totals = _pool(self.values, self.totals, codes, len(groups))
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
            labels = {
                groupby: pd.Index(self.groups).take(groups),
                replicate: pd.Index(names.to_numpy()).take(samples),
            }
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


def _check_top_n(top_n):
    if isinstance(top_n, bool) or not isinstance(top_n, (int, np.integer)) or top_n <= 0:
        raise ValueError("top_n must be a positive integer or None.")


def usage(adata, gene, groupby, *, top_n=2, transcripts=None, groups=None, layer="counts") -> Usage:
    """Pool all measured isoforms of the gene, then select which rows to show."""
    groups, codes = _groups(adata, groupby, groups)
    mask = gene_mask(adata, gene)
    ids = adata.var_names[mask]
    counts = count_layer(adata, layer, mask)
    # Coordinate plots also show unlabelled rows outside the ranking groups.
    totals = row_totals(counts)
    panels = adata.varm.get("allos_measured")
    if panels is not None:
        label = adata.uns["allos"]["concat_label"]
        samples = adata.obs[label].iloc[codes >= 0].unique()
        # A union may contain IDs assayed only outside the selected groups.
        # Older pseudobulks lack union flags, so preserve the warning there.
        union = adata.varm.get("allos_measured_any")
        if union is None and "pseudobulk" not in adata.uns["allos"]:
            union = panels
        if union is not None and len(samples):
            present = union.loc[ids, samples].any(axis=1).to_numpy()
            if not present.any():
                raise ValueError(f"No measured transcripts for {gene} in the selected groups.")
            if not present.all():
                if counts[codes >= 0][:, ~present].sum():
                    raise ValueError("Counts found for an unmeasured transcript.")
                ids, counts = ids[present], counts[:, present]
        if not panels.loc[ids, samples].to_numpy().all():
            warn(
                f"Some {gene} transcripts are absent from an input panel. "
                "Padded zeros cannot establish non-expression. Check varm['allos_measured'] "
                "before interpreting usage.",
                stacklevel=2,
            )
    if groupby is None:
        pooled, gene_counts = counts, totals
    else:
        pooled, gene_counts = _pool(counts, totals, codes, len(groups))

    shown = _select(ids, transcripts, "transcripts")
    if transcripts is None and top_n is not None:
        _check_top_n(top_n)
        # Summing fractions gives the same ranking as averaging over covered rows.
        weights = np.divide(1.0, gene_counts, out=np.zeros(len(groups)), where=gene_counts > 0)
        scores = pooled.T @ weights
        shown = ids[np.argsort(-scores, kind="stable")[:top_n]]

    idx = ids.get_indexer(shown)
    values = counts[:, idx]
    if groupby is None:
        # A table and a map can share the same dense selected columns.
        pooled = values = _dense(values)
    else:
        pooled = pooled[:, idx]
    return Usage(
        shown.tolist(),
        groups.tolist(),
        codes,
        ids,
        values,
        totals,
        pooled,
        gene_counts,
    )
