"""One sparse sum per observed group or group–replicate pair."""

from copy import deepcopy

import numpy as np
import pandas as pd
from anndata import AnnData
from scipy import sparse

from . import _genes
from ._proteins import PROTEINS
from .io._core import _frame_values, _membership
from .transcript_data import MODELS


def bins(codes, size):
    """Reusable sum operator. A code of -1 excludes an observation."""
    return _membership(codes, size).T.tocsr()


def pairs(codes, labels):
    """Observed pairs in group order, then first-seen replicate order."""
    valid = (codes >= 0) & labels.notna().to_numpy()
    if not valid.any():
        raise ValueError(f"No observed replicates in obs[{labels.name!r}] for these groups.")
    donors, names = pd.factorize(labels[valid], sort=False)
    keys, inverse = np.unique(codes[valid] * len(names) + donors, return_inverse=True)
    groups, samples = np.divmod(keys, len(names))
    positions = np.full(len(codes), -1)
    positions[valid] = inverse
    return groups, samples, names, positions


def design(adata, groupby, replicate, covariates):
    if not isinstance(groupby, str) or groupby not in adata.obs:
        raise ValueError("groupby must name an obs column.")
    if isinstance(covariates, str):
        covariates = [covariates]
    covariates = [] if covariates is None else list(covariates)
    keys = [groupby] if replicate is None else [groupby, replicate]
    keys += covariates
    if len(set(keys)) != len(keys) or any(
        not isinstance(k, str) or k not in adata.obs or k in ("psbulk_cells", "psbulk_counts")
        for k in keys
    ):
        raise ValueError("Use distinct obs columns for groupby, replicate and covariates.")
    previous = adata.uns.get("allos", {}).get("pseudobulk")
    if previous is not None and replicate is not None and replicate not in previous["keys"]:
        raise ValueError("The original pseudobulk did not retain this replicate as a grouping key.")
    return covariates


def cell_weights(adata):
    """Read the number of original cells per profile, including after H5AD reload."""
    if "psbulk_cells" not in adata.obs:
        raise ValueError("Missing pseudobulk metadata in obs['psbulk_cells'].")
    weights = adata.obs["psbulk_cells"].to_numpy()
    if weights.dtype.kind not in "iu" or (weights < 1).any() or weights.sum(dtype=float) >= 2**63:
        raise ValueError("Expected positive integer psbulk_cells within int64 range.")
    return weights.astype(np.int64, copy=False)


def aggregate(adata, counts, codes, size, replicate, covariates):
    """Return a sample table and sums without copying AnnData or expanding missing pairs."""
    if replicate is None:
        positions = codes
        meta = pd.DataFrame({"group": np.arange(size)})
    else:
        labels = adata.obs[replicate]
        if labels[codes >= 0].isna().any():
            raise ValueError("Missing replicate labels in selected groups.")
        groups, samples, names, positions = pairs(codes, labels)
        meta = pd.DataFrame({"group": groups, "rep": names.take(samples)})
    operator = bins(positions, len(meta))
    if "pseudobulk" in adata.uns.get("allos", {}):
        meta["cells"] = operator @ cell_weights(adata)
    else:
        meta["cells"] = np.diff(operator.indptr).astype(np.int64, copy=False)
    valid = positions >= 0
    for i, key in enumerate(covariates):
        values = adata.obs[key][valid]
        grouped = values.groupby(positions[valid])
        if values.isna().any() or grouped.nunique().gt(1).any():
            raise ValueError(f"Covariate {key!r} must be present and constant within each sample.")
        meta[f"v{i}"] = grouped.first().array
    # Already one row per requested sample, in the requested order.
    identity = len(meta) == len(codes) and np.array_equal(positions, np.arange(len(codes)))
    return meta, counts if identity else operator @ counts, operator


def panels(adata, operator):
    """Encode the set of input libraries for each row, sharing identical panel flags."""
    measured = adata.varm.get("allos_measured")
    if measured is None:
        return None, None, None
    label = adata.uns.get("allos", {}).get("concat_label")
    if (
        label not in adata.obs
        or not isinstance(measured, pd.DataFrame)
        or not measured.columns.is_unique
        or not all(pd.api.types.is_bool_dtype(t) for t in measured.dtypes)
        or measured.isna().any().any()
    ):
        raise ValueError("Invalid allos_measured flags or missing concat_label.")
    source = measured.columns.get_indexer(adata.obs[label])
    if (source[operator.indices] < 0).any():
        raise ValueError("Unknown input library in allos_measured.")
    sources = operator @ _membership(source, measured.shape[1])
    sources.sort_indices()
    profiles, index = {}, []
    for row in range(sources.shape[0]):
        ids = tuple(sources.indices[sources.indptr[row] : sources.indptr[row + 1]])
        index.append(profiles.setdefault(ids, len(profiles)))
    flags = pd.DataFrame(
        {f"panel_{n}": measured.iloc[:, list(ids)].all(axis=1) for ids, n in profiles.items()}
    )
    # A False in the intersection can mean either a partial panel or an
    # unused column in a union. Keep the union too, even across repeated pooling.
    any_input = adata.varm.get("allos_measured_any")
    if any_input is None:
        if "pseudobulk" in adata.uns.get("allos", {}):
            # Earlier files recorded only intersections. Treat ambiguous IDs as partial.
            return flags, flags | True, np.asarray(index)
        any_input = measured
    elif (
        not isinstance(any_input, pd.DataFrame)
        or not any_input.columns.equals(measured.columns)
        or not all(pd.api.types.is_bool_dtype(t) for t in any_input.dtypes)
        or any_input.isna().any().any()
        or (measured & ~any_input).any().any()
    ):
        raise ValueError("Invalid allos_measured_any panel flags.")
    union = pd.DataFrame(
        {f"panel_{n}": any_input.iloc[:, list(ids)].any(axis=1) for ids, n in profiles.items()}
    )
    return flags, union, np.asarray(index)


def pseudobulk(
    adata: AnnData,
    groupby: str,
    *,
    replicate: str | None = None,
    groups=None,
    layer: str = "counts",
    covariates=None,
) -> AnnData:
    """Sum raw counts into an independent AnnData for pooled plots and testing.

    Each observed group or group–replicate pair yields one row. Missing group
    labels are excluded. Pass groups to select and order labels. Replicate
    labels must be complete within those groups. Optional covariates are obs
    columns constant within each output row. No samples or features are
    removed by count thresholds.

    X and layers["counts"] are separate CSR matrices. obs["psbulk_cells"]
    counts original cells or spots, and obs["psbulk_counts"] sums the retained
    features. Transcript models and feature metadata follow the columns.
    Unassigned counts stay separate. Cell embeddings and derived Allos count
    QC columns are omitted. Retained string labels preserve their group order.

    Use replicate="donor" to retain biological replication for SwitchSearch.
    Dot plots, violins and mean per-cell CP10k require the original data.
    """
    from ._usage import _groups

    covariates = design(adata, groupby, replicate, covariates)
    labels, codes = _groups(adata, groupby, groups)
    counts = _genes.raw_layer(adata, layer)
    meta, summed, operator = aggregate(adata, counts, codes, len(labels), replicate, covariates)
    summed = sparse.csr_matrix(summed, copy=summed is counts)
    keys = [groupby] if replicate is None else [groupby, replicate]
    first = operator.indices[operator.indptr[:-1]]
    obs = adata.obs.iloc[first][keys + covariates].copy()
    # H5AD converts repeated strings to sorted categories. Freeze contrast order first.
    original = adata.obs[groupby].dtype
    if isinstance(original, pd.CategoricalDtype) or all(isinstance(v, str) for v in labels):
        obs[groupby] = pd.Categorical.from_codes(
            meta.group.to_numpy(), categories=labels, ordered=getattr(original, "ordered", False)
        )
    # A retained condition can later become groupby. Preserve its first-seen
    # order just as for the original group, including when writing to H5AD.
    for key in [*keys[1:], *covariates]:
        values = obs[key]
        if not isinstance(values.dtype, pd.CategoricalDtype) and all(
            isinstance(v, str) for v in values
        ):
            obs[key] = pd.Categorical(values, categories=pd.unique(values))
    obs.index = pd.Index([f"pb_{i}" for i in range(len(meta))])
    obs["psbulk_cells"] = meta.cells.to_numpy()
    obs["psbulk_counts"] = _genes.row_totals(summed)
    # A subset changes feature totals and cell prevalence is lost in sums.
    derived = ["total_counts", "n_cells_by_counts", "mean_counts", "gene_counts", "pct_gene_counts"]
    var = adata.var.drop(columns=[f"allos_{name}" for name in derived], errors="ignore")
    result = AnnData(X=summed.copy(), layers={"counts": summed}, obs=obs, var=var.copy())
    info = result.uns["allos"] = deepcopy(adata.uns.get("allos", {}))
    info["pseudobulk"] = {"keys": keys, "layer": layer}
    for key in (MODELS, PROTEINS, "transcript_membership"):
        if key in adata.varm:
            result.varm[key] = adata.varm[key].copy()
    for key in [*keys, *covariates]:
        palette = adata.uns.get(f"{key}_colors")
        categories = getattr(adata.obs[key].dtype, "categories", None)
        if palette is not None and categories is not None and len(palette) == len(categories):
            order = categories.get_indexer(obs[key].cat.categories)
            result.uns[f"{key}_colors"] = np.asarray(palette)[order]
    if "allos_measured" in adata.varm:
        flags, union, index = panels(adata, operator)
        label = "allos_panel"
        while label in result.obs:
            label = "_" + label
        result.varm["allos_measured"] = flags
        result.varm["allos_measured_any"] = union
        result.obs[label] = flags.columns.take(index)
        info["concat_label"] = label
    if "unassigned" in adata.obsm:
        extra = adata.obsm["unassigned"]
        frame = isinstance(extra, pd.DataFrame)
        values = _frame_values(extra) if frame else extra
        pooled = operator @ _genes._integer_counts(values)
        if frame and not sparse.issparse(pooled):
            pooled = pd.DataFrame(pooled, index=result.obs_names, columns=extra.columns)
        elif frame:
            result.uns["unassigned_genes"] = extra.columns.tolist()
        elif "unassigned_genes" in adata.uns:
            result.uns["unassigned_genes"] = deepcopy(adata.uns["unassigned_genes"])
        result.obsm["unassigned"] = pooled
    return result
