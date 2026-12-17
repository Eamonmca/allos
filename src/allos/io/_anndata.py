"""Inspect count sources and select one without editing the input AnnData."""

from __future__ import annotations

from copy import deepcopy
from warnings import warn

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

from ..transcript_data import MODELS
from ._core import GeneSymbols, _build, _check_counts


def _sources(adata: ad.AnnData):
    if adata.X is not None:
        yield "X", adata.X
    for name in adata.layers:
        # Some AnnData versions include X under the None key.
        if name is not None:
            yield f"layers[{name!r}]", adata.layers[name]
    if adata.raw is not None and adata.raw.X is not None:
        yield "raw.X", adata.raw.X


def _blocks(x):
    if isinstance(x, np.ndarray) or sparse.issparse(x):
        yield x
        return
    # Backed matrices expose slices. Read along the compressed axis.
    by_column = getattr(x, "format", None) == "csc"
    height, width = x.shape[::-1] if by_column else x.shape
    step = max(1, min(2048, 2_000_000 // max(1, width)))
    for start in range(0, height, step):
        take = slice(start, start + step)
        yield x[:, take] if by_column else x[take, :]


def inspect_counts(adata: ad.AnnData) -> pd.DataFrame:
    """Check the values in X, each layer and raw.X without changing the object.

    Each row reports the matrix dimensions, dtype, storage and whether the
    values are finite, nonnegative whole numbers. No cell or transcript
    identifiers are returned. The checks can rule out a matrix, but cannot
    confirm whether a pipeline applied a transformation. Verify provenance
    before selecting counts. Backed matrices are checked in blocks.
    """
    if not isinstance(adata, ad.AnnData):
        raise TypeError("Pass an AnnData object to inspect_counts.")
    rows = []
    for name, x in _sources(adata):
        issue = ""
        try:
            if 0 in x.shape:
                raise ValueError("Empty matrix.")
            for block in _blocks(x):
                _check_counts(block)
        except ValueError as exc:
            issue = str(exc).split(". ")[0].rstrip(".")
        rows.append((name, *x.shape, str(x.dtype), getattr(x, "format", "dense"), not issue, issue))
    columns = ["matrix", "n_obs", "n_vars", "dtype", "storage", "valid_values", "issue"]
    return pd.DataFrame(rows, columns=columns).set_index("matrix")


def _materialize(x, *, copy=False):
    """Load backed matrices only when converting, leaving sparse matrices sparse."""
    if isinstance(x, np.ndarray) or sparse.issparse(x):
        return x.copy() if copy else x
    return x.to_memory() if hasattr(x, "to_memory") else x[:]


def from_anndata(
    adata: ad.AnnData,
    *,
    layer: str | None = None,
    use_raw: bool = False,
    transcript_key: str | None = None,
    gene_symbols: GeneSymbols | None = None,
    sample: str | None = None,
) -> ad.AnnData:
    """Copy one transcript count matrix from an existing AnnData.

    Parameters
    ----------
    adata
        Existing transcript-level data. Prefer ``.layers["counts"]`` when it is
        present. Otherwise use ``.X`` if it is the only matrix. When several
        other sources are present, choose one explicitly. Invalid counts
        always raise an error without falling back to a different source.
    layer
        Explicitly select the source layer, for example ``layer="umi"``.
        Use ``layer="X"`` to select the working matrix explicitly.
    use_raw
        Select ``adata.raw.X`` and its own ``adata.raw.var`` instead. Mutually
        exclusive with layer. Confirm the original values are counts.
    transcript_key
        Use this column of the selected feature table as the transcript
        identifiers. By default use its existing index.
    gene_symbols
        The selected feature table must have a ``gene_symbol`` column. To
        supply it, pass a mapping or Series keyed by transcript ID or name
        a column to rename, e.g. ``gene_symbols="gene_id"`` for legacy symbols.
    sample
        Optional label for all observations. Conflicting sample labels raise
        an error.

    Returns
    -------
    anndata.AnnData
        A new object with independent CSR counts in ``.layers["counts"]``.
        With a named source layer, the existing ``.X`` is copied unchanged.
        With ``use_raw=True``, ``.X`` starts from raw counts on the raw feature
        axis. The result keeps ``.obs``, the selected ``.var``, ``.obsm``,
        ``.obsp``, ``.uns`` and aligned Allos transcript and protein records. Other layers,
        raw snapshots and feature embeddings are omitted. The input is left
        unchanged. Reopen complete saved analyses with ``anndata.read_h5ad``.
    """
    if not isinstance(adata, ad.AnnData):
        raise TypeError("Pass an AnnData object to from_anndata.")
    from .._genes import check_features

    check_features(adata)
    if use_raw and layer is not None:
        raise ValueError("Choose either layer or use_raw=True.")
    if not use_raw and layer is None:
        if "counts" in adata.layers:
            layer = "counts"
        elif adata.raw is not None or any(key is not None for key in adata.layers):
            raise ValueError(
                'Choose the count source with layer="X", a named layer, or use_raw=True. '
                "Check al.io.inspect_counts(adata)."
            )
    if layer == "X" and "X" in adata.layers:
        raise ValueError('Rename the layer called "X" to distinguish it from adata.X.')
    working = None
    if use_raw:
        if adata.raw is None:
            raise ValueError("No raw snapshot. Check al.io.inspect_counts(adata).")
        x, var = adata.raw.X, adata.raw.var
    elif layer not in (None, "X"):
        if layer not in adata.layers:
            raise KeyError(f"Unknown layer {layer!r}. Check al.io.inspect_counts(adata).")
        x, var = adata.layers[layer], adata.var
        if adata.X is not None:
            working = _materialize(adata.X, copy=True)
    else:
        x, var = adata.X, adata.var
    if x is None:
        raise ValueError("No matrix at this source. Check al.io.inspect_counts(adata).")
    if transcript_key is not None:
        if transcript_key not in var:
            raise KeyError(f"No {transcript_key!r} column in the selected feature table.")
        var = var.set_index(transcript_key, drop=False).rename_axis(None)
    result = _build(
        _materialize(x),
        obs=adata.obs,
        var=var,
        gene_symbols=gene_symbols,
        sample=sample,
        working=working,
    )
    for source, target in [(adata.obsm, result.obsm), (adata.obsp, result.obsp)]:
        for name, value in source.items():
            target[name] = value.copy()
    metadata = dict(adata.uns)
    if "_transcript_gtf" in metadata:
        # A legacy registration may contain an unserialisable index or an open FASTA.
        for key in ("transcript_data", "_transcript_gtf", "_transcript_fasta"):
            metadata.pop(key, None)
        warn(
            "Legacy transcript registration omitted. Reattach the GTF with "
            "al.pp.annotate_transcripts before saving.",
            stacklevel=2,
        )
    result.uns = deepcopy(metadata)
    source_varm = adata.raw.varm if use_raw else adata.varm
    if "allos_measured" in source_varm:
        panels = source_varm["allos_measured"]
        if not panels.index.equals(result.var_names):
            raise ValueError("Selected transcript IDs differ from the input panels.")
        result.varm["allos_measured"] = panels.copy()
        if "allos_measured_any" in source_varm:
            result.varm["allos_measured_any"] = source_varm["allos_measured_any"].copy()
    elif use_raw and "allos_measured" in adata.varm:
        result.uns.get("allos", {}).pop("concat_label", None)
    if MODELS in source_varm:
        models = source_varm[MODELS]
        if not models.index.equals(result.var_names):
            raise ValueError("Selected transcript IDs differ from the attached models.")
        result.varm[MODELS] = models.copy()
        from .._proteins import PROTEINS

        if PROTEINS in source_varm:
            result.varm[PROTEINS] = source_varm[PROTEINS].copy()
    elif use_raw and MODELS in adata.varm:
        # This snapshot predates annotation and may have a different transcript axis.
        meta = result.uns["allos"]
        for key in ("schema", "gtf_sha256", "coordinates"):
            meta.pop(key, None)
        if not meta:
            del result.uns["allos"]
    if use_raw or working is None:
        # X now contains the chosen counts. Do not retain a stale Scanpy transform flag.
        result.uns.pop("log1p", None)
    return result
