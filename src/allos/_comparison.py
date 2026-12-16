"""Align pooled gene counts across two independent count matrices."""

import numpy as np
import pandas as pd

from . import _genes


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


def compare_gene_counts(adata, other, *, layer="counts", other_layer="counts"):
    """Match gene keys, checking symbols and stable IDs when both are available."""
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
    x, y = np.log1p(a["counts"]), np.log1p(b["counts"])
    return pd.DataFrame(
        {
            "counts_a": a["counts"],
            "counts_b": b["counts"],
            "log_mean": (x + y) / 2,
            "log_difference": y - x,
        }
    )
