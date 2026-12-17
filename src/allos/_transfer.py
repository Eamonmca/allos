"""Align selected observation annotations and embeddings by cell identity."""

from collections.abc import Sequence
from warnings import warn

import numpy as np
import pandas as pd
from anndata import AnnData
from scipy import sparse

from .io._core import _names, _valid_key

Keys = str | Sequence[str]


def _keys(value, arg):
    if value is None:
        return []
    keys = [value] if isinstance(value, str) else list(value)
    if not keys or any(not _valid_key(k) for k in keys) or len(keys) != len(set(keys)):
        raise ValueError(f"{arg} must contain distinct, nonempty H5AD-safe names.")
    return keys


def _index(data, on, side):
    if not data.obs.columns.is_unique:
        raise ValueError(f"Duplicate obs column names in {side}.")
    if not on:
        return _names(data.obs_names, f"{side} observation")
    for key in on:
        if key not in data.obs:
            raise ValueError(f"No {key!r} in {side}.obs.")
        values = data.obs[key]
        if values.isna().any() or values.astype(str).str.strip().eq("").any():
            raise ValueError(f"Missing or blank {key!r} in {side}.obs.")
    index = pd.MultiIndex.from_frame(data.obs[on])
    if not index.is_unique:
        raise ValueError(f"Duplicate keys in {side} for {on}. Include sample and barcode in on.")
    return index


def _embedding(value, positions, names):
    """Retain every component. Missing matches must never pick the last observation."""
    columns = value.columns if isinstance(value, pd.DataFrame) else None
    if columns is not None:
        value = value.to_numpy()
    if value.ndim != 2 or value.dtype.kind not in "iuf" or np.ma.is_masked(value):
        raise ValueError("Expected a two-dimensional numeric embedding.")
    missing = positions < 0
    if sparse.issparse(value):
        if missing.any():
            # Index -1 now refers to an explicit missing row, not a cell or an implicit zero.
            blank = np.full(
                (1, value.shape[1]), np.nan, dtype=np.result_type(value.dtype, np.float32)
            )
            value = sparse.vstack([value, sparse.csr_matrix(blank)], format="csr")
        return value[positions].copy()
    out = np.asarray(value)[positions]
    if missing.any():
        if out.dtype.kind != "f":
            out = out.astype(float)
        out[missing] = np.nan
    return pd.DataFrame(out, index=names, columns=columns) if columns is not None else out


def transfer_obs(
    target: AnnData,
    source: AnnData,
    *,
    columns: Keys | None = None,
    obsm: Keys | None = None,
    on: Keys | None = None,
    overwrite: bool = False,
) -> np.ndarray:
    """Copy selected obs columns and embeddings from source into target in place.

    Match unique obs_names by default, or pass shared obs columns such as
    ``on=["sample", "barcode"]``. Keys must be complete and unique on both
    sides. Supply a name or sequence of names for ``columns`` and/or ``obsm``.
    Existing fields require ``overwrite=True``, which replaces the entire field.

    Return a boolean match mask in target order. Unmatched cells are kept
    with missing values and a warning. No overlap raises an error. For a
    partial match, plot the embedding on ``target[matched].copy()``.
    """
    if not isinstance(target, AnnData) or not isinstance(source, AnnData):
        raise TypeError("Pass target and source AnnData objects.")
    if target.is_view:
        raise ValueError("Use .copy() before transferring into an AnnData view.")
    if not isinstance(overwrite, bool):
        raise TypeError("overwrite must be True or False.")
    columns, obsm, on = _keys(columns, "columns"), _keys(obsm, "obsm"), _keys(on, "on")
    if not columns and not obsm:
        raise ValueError("Select obs columns or obsm keys to transfer.")
    protected = {*on, target.obs_names.name, target.uns.get("allos", {}).get("concat_label")}
    for slot, keys in (("obs", columns), ("obsm", obsm)):
        for key in keys:
            if key not in getattr(source, slot):
                raise ValueError(f"No {key!r} in source.{slot}.")
            if key in getattr(target, slot) and not overwrite:
                raise ValueError(
                    f"target.{slot}[{key!r}] exists. Use overwrite=True to replace it."
                )
            if (slot == "obs" and (key in protected or key.startswith("allos_"))) or (
                slot == "obsm" and key in {"unassigned", "summary"}
            ):
                raise ValueError(f"Cannot replace matching keys or Allos data in {slot}[{key!r}].")

    positions = _index(source, on, "source").get_indexer(_index(target, on, "target"))
    matched = positions >= 0
    if not matched.any():
        raise ValueError("No matching observations. Check sample names, barcodes and suffixes.")

    # Stage both parts before writing. Reindex positional rows to preserve categories
    # even when the source and target names are unrelated.
    obs = source.obs[columns].reset_index(drop=True)
    # Use nullable integers and booleans so missing rows survive an H5AD round trip.
    if not matched.all():
        for key in obs.select_dtypes(include=["bool", "integer"]):
            obs[key] = obs[key].convert_dtypes()
    obs = obs.reindex(positions)
    embeddings = {k: _embedding(source.obsm[k], positions, target.obs_names) for k in obsm}
    if not matched.all():
        warn(
            f"Matched {matched.sum()} of {target.n_obs} observations. "
            "Unmatched rows have missing values in transferred fields.",
            stacklevel=2,
        )
    for key in columns:
        # H5AD cannot infer a string type from a column of missing objects.
        values = obs[key]
        if values.dtype == object and values.isna().all():
            values = values.astype("category")
        target.obs[key] = values.array
    target.obsm.update(embeddings)
    return matched


def transfer_obsm(
    target: AnnData, source: AnnData, *, key: str, on: Keys | None = None, overwrite: bool = False
) -> np.ndarray:
    """Copy one embedding by exact cell identity and return the transfer_obs match mask."""
    return transfer_obs(target, source, obsm=key, on=on, overwrite=overwrite)
