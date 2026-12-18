"""Observation coordinates and point colours shared by isoform maps."""

import numpy as np
from scipy import sparse

from ._usage import _ratio, usage


def coordinates(adata, basis):
    """Resolve a Scanpy basis, preferring the exact obsm key, in observation order."""
    if not isinstance(basis, str) or not basis.strip():
        raise ValueError("Provide a nonempty basis name.")
    key = basis if basis in adata.obsm else f"X_{basis}"
    if key not in adata.obsm:
        raise ValueError(f"No coordinates for basis {basis!r} in obsm.")
    xy = adata.obsm[key]
    if sparse.issparse(xy):
        xy = xy[:, :2].toarray()
    xy = np.asanyarray(xy)
    if xy.ndim != 2 or not adata.n_obs or xy.shape[1] < 2:
        raise ValueError(f"Expected at least two coordinates per observation in obsm[{key!r}].")
    xy = xy[:, :2]
    if xy.dtype.kind not in "iuf" or np.ma.is_masked(xy) or not np.isfinite(xy).all():
        raise ValueError(f"Expected finite numeric coordinates in obsm[{key!r}].")
    return np.array(xy, dtype=float, copy=True)


def plot_values(
    adata,
    gene,
    *,
    metric="counts",
    top_n=2,
    transcripts=None,
    groupby=None,
    groups=None,
    layer="counts",
    min_gene_counts=1,
):
    """Rank as in isoform_usage, then colour individual observations, including unlabelled rows."""
    if metric not in ("counts", "cp10k", "psi", "detection"):
        raise ValueError("metric must be 'counts', 'cp10k', 'psi' or 'detection'.")
    if (
        isinstance(min_gene_counts, bool)
        or not isinstance(min_gene_counts, (int, np.integer))
        or min_gene_counts < 1
    ):
        raise ValueError("min_gene_counts must be a positive integer.")
    if metric != "psi" and min_gene_counts != 1:
        raise ValueError("min_gene_counts requires metric='psi'.")
    data = usage(
        adata, gene, groupby, top_n=top_n, transcripts=transcripts, groups=groups, layer=layer
    )
    if metric == "psi":
        values = _ratio(data.counts, data.totals)
        values[data.totals < min_gene_counts] = np.nan
    elif metric == "cp10k":
        values = _ratio(data.counts, data.library_size(adata.layers[layer]))
        values *= 1e4
    elif metric == "detection":
        values = (data.counts > 0).astype(float)
    else:
        values = data.counts.astype(float)

    panels = adata.varm.get("allos_measured")
    if panels is not None:
        sample = adata.obs[adata.uns["allos"]["concat_label"]]
        source = panels.columns.get_indexer(sample)
        if (source < 0).any():
            raise ValueError("Every observation needs a source label in varm['allos_measured'].")
        if metric == "psi":
            # A missing sibling changes the denominator, even when hidden by top_n.
            missing = ~panels.loc[data.measured].all(axis=0).to_numpy()
        else:
            missing = ~panels.loc[data.ids].to_numpy().T
        values[missing[source]] = np.nan
    return data, values
