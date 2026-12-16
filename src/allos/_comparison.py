"""Compare observation quality and pooled gene counts across independent libraries."""

from collections.abc import Mapping
from warnings import warn

import numpy as np
import pandas as pd
from anndata import AnnData

from . import _genes, _qc, pp


def _library(adata, layer, min_counts, min_transcripts):
    """Reduce one observation table before opening the next library."""
    if min_counts is None and min_transcripts is None:
        obs = _qc.metrics(adata, layer, observations_only=True)
    else:
        obs = pp.filter_cells(
            adata, layer=layer, min_counts=min_counts, min_transcripts=min_transcripts, preview=True
        )
    counts = obs["total_counts"]
    total = counts.sum()
    row = {
        "n_obs": len(obs),
        "n_vars": adata.n_vars,
        "total_counts": total,
        "median_counts": counts.median(),
        "median_transcripts": obs["n_transcripts_by_counts"].median(),
        "median_genes": obs["n_genes_by_counts"].median(),
        "median_multi_isoform_genes": obs["n_genes_multi_isoform"].median(),
        "pct_empty": 100.0 * counts.eq(0).mean(),
    }
    if "unassigned_counts" in obs:
        row["unassigned_counts"] = obs["unassigned_counts"].sum()
    if "keep" in obs:
        keep = obs["keep"]
        row["n_obs_kept"] = keep.sum()
        row["pct_obs_kept"] = 100.0 * keep.mean()
        row["pct_counts_kept"] = 100.0 * counts[keep].sum() / total if total else np.nan
    return row


def _same_panel(panels):
    """Compare measured IDs and known assignments, regardless of feature order."""
    reference = next(iter(panels))
    symbols = reference.var["gene_symbol"].to_numpy()
    known = np.full(reference.n_vars, "", dtype=object)
    for data in panels:
        if reference.n_vars != data.n_vars:
            return False
        order = data.var_names.get_indexer(reference.var_names)
        if (order < 0).any() or not np.array_equal(
            symbols, data.var["gene_symbol"].to_numpy()[order]
        ):
            return False
        ids = _genes._gene_ids(data, None)
        if ids is not None:
            current = ids.to_numpy()[order]
            if ((known != "") & (current != "") & (known != current)).any():
                return False
            np.copyto(known, current, where=current != "")
    return True


def compare_qc(datasets, *, layer="counts", min_counts=None, min_transcripts=None):
    """Compare per-observation medians and optional retention without aligning panels."""
    if not isinstance(datasets, Mapping) or len(datasets) < 2:
        raise ValueError("Provide a mapping of at least two named datasets.")
    labels = {k.strip() for k in datasets if isinstance(k, str) and k.strip()}
    if len(labels) != len(datasets):
        raise ValueError("Dataset labels must be distinct, nonempty strings.")
    rows = []
    for label, adata in datasets.items():
        if not isinstance(adata, AnnData):
            raise TypeError(f"Dataset {label!r} must be an AnnData.")
        if not adata.n_obs or not adata.n_vars:
            raise ValueError(f"Dataset {label!r} needs observations and transcripts.")
        rows.append(_library(adata, layer, min_counts, min_transcripts))
    if not _same_panel(datasets.values()):
        warn(
            "Measured transcript IDs or their gene assignments differ. "
            "Per-observation medians and thresholds may not be comparable.",
            stacklevel=2,
        )
    result = pd.DataFrame(rows, index=pd.Index(datasets, name="dataset"))
    if "unassigned_counts" in result:
        _qc._assignment(result, result["unassigned_counts"])
        del result["unassigned_counts"]
    return result


def _totals(adata, layer):
    meta = adata.uns.get("allos", {})
    if not isinstance(meta, dict):
        raise ValueError("Expected uns['allos'] to be a metadata dictionary.")
    counts = _genes.count_layer(adata, layer)
    totals = np.asarray(counts.sum(axis=0)).ravel()
    if meta.get("feature_type") == "gene":
        if not adata.var_names.is_unique or not all(k.strip() for k in adata.var_names):
            raise ValueError("Gene counts require unique, nonempty gene keys in var_names.")
        genes = adata.var.reindex(columns=["gene_symbol", "gene_id"]).copy()
    else:
        codes, genes = _genes.gene_map(adata)
        # Sum over observations first. No expanded cell-by-gene matrix is needed.
        totals = _genes.pooled_gene_totals(totals, codes, len(genes))
    genes["counts"] = totals
    return genes


def compare_gene_counts(adata, other, *, layer="counts", other_layer="counts", scale="counts"):
    """Match gene keys, checking symbols and stable IDs when both are available."""
    if scale not in ("counts", "cpm"):
        raise ValueError("scale must be 'counts' or 'cpm'.")
    a, b = _totals(adata, layer), _totals(other, other_layer)
    genes = a.index.intersection(b.index, sort=False)
    if genes.empty:
        raise ValueError("No shared gene keys. Check gene symbols and stable IDs.")
    a, b = a.loc[genes], b.loc[genes]
    for key in ("gene_symbol", "gene_id"):
        if key in a and key in b:
            x, y = (frame[key].astype(object).fillna("") for frame in (a, b))
            conflict = x.ne("") & y.ne("") & x.ne(y)
            if conflict.any():
                raise ValueError(f"Conflicting {key} for shared gene {genes[conflict][0]!r}.")
    result = pd.DataFrame({"counts_a": a["counts"], "counts_b": b["counts"]})
    if scale == "cpm":
        for side in ("a", "b"):
            counts = result[f"counts_{side}"]
            total = counts.sum()
            if not total:
                raise ValueError("CPM needs positive counts over shared genes in both datasets.")
            result[f"cpm_{side}"] = counts / total * 1e6
    x, y = np.log1p(result[f"{scale}_a"]), np.log1p(result[f"{scale}_b"])
    result["log_mean"] = (x + y) / 2
    result["log_difference"] = y - x
    return result
