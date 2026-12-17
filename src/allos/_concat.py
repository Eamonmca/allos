"""Combine independent transcript count libraries along the observation axis."""

from collections.abc import Mapping
from typing import Literal
from warnings import warn

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

from . import _aggregate, _genes, pp
from ._concat_metadata import attach_metadata
from .io._core import _names, _valid_key


def _pseudobulk(data):
    """Compare grouping keys across in-memory and H5AD-loaded profiles."""
    meta = data.uns.get("allos", {})
    if "pseudobulk" not in meta:
        if "psbulk_cells" in data.obs and "psbulk_counts" in data.obs:
            raise ValueError("Pseudobulk columns require Allos pseudobulk metadata.")
        return None
    info = meta["pseudobulk"]
    if not isinstance(info, Mapping) or not isinstance(info.get("layer"), str):
        raise ValueError("Invalid pseudobulk metadata.")
    keys = info.get("keys")
    if (
        not isinstance(keys, (list, tuple, np.ndarray))
        or (isinstance(keys, np.ndarray) and keys.ndim != 1)
        or len(keys) not in (1, 2)
        or any(not isinstance(key, str) or key not in data.obs for key in keys)
        or len(set(keys)) != len(keys)
        or data.obs[list(keys)].isna().any().any()
    ):
        raise ValueError("Missing or invalid pseudobulk grouping keys.")
    return {"keys": list(keys), "layer": info["layer"]}


def concat(
    datasets: Mapping[str, ad.AnnData],
    *,
    join: Literal["inner", "outer"] = "outer",
    label: str = "sample",
    index_unique: str | None = "-",
    layer: str = "counts",
) -> ad.AnnData:
    """Stack named transcript libraries by exact transcript ID using anndata.concat.

    Each key supplies an obs[label] value and, by default, a cell-name suffix.
    Set index_unique=None for already unique observation IDs. Original barcodes
    remain in obs["barcode"]. The outer join retains every transcript, recording
    input membership in varm["allos_measured"]. Inner keeps only shared IDs.

    Allos pseudobulks can be joined when grouping keys and source layers
    match. Original cell counts follow each profile and psbulk_counts is
    recomputed on the retained transcripts. Keep pooled and cell inputs separate.

    Return fresh sparse raw counts in X and an independent layers["counts"].
    Keep obs annotations, gene assignments, compatible GTF models, unassigned
    counts and common spatial coordinates. Other layers, embeddings, graphs and
    per-library analysis results are omitted. Inputs are never modified.
    """
    if not isinstance(datasets, Mapping) or len(datasets) < 2:
        raise ValueError("Provide a mapping of at least two named datasets.")
    if join not in ("outer", "inner"):
        raise ValueError("join must be 'outer' or 'inner'.")
    if (
        not _valid_key(label)
        or label in ("barcode", "psbulk_cells", "psbulk_counts")
        or label.startswith("allos_")
    ):
        raise ValueError("Choose a nonempty label distinct from barcode and Allos QC columns.")
    if index_unique is not None and not isinstance(index_unique, str):
        raise ValueError("index_unique must be a string or None.")
    parts, names = {}, []
    refresh = False
    bulk = None
    for key, data in datasets.items():
        if not _valid_key(key) or not isinstance(data, ad.AnnData):
            raise ValueError("Use nonempty H5AD-safe dataset names and AnnData values.")
        if not data.n_obs or not data.n_vars:
            raise ValueError(f"{key!r} needs observations and transcripts.")
        counts = sparse.csr_matrix(_genes.count_layer(data, layer))
        if (
            "allos_measured" in data.varm
            or "allos_measured_any" in data.varm
            or "concat_label" in data.uns.get("allos", {})
        ):
            raise ValueError("Pass original libraries together to preserve transcript membership.")
        current = _pseudobulk(data)
        if parts and current != bulk:
            raise ValueError(
                "Join cells separately from pseudobulks. Pseudobulk inputs must share "
                "the same grouping keys and source layer."
            )
        bulk = current
        ids = _names(data.obs_names, "observation").rename(None)
        _names(data.var_names, "transcript")
        names.append(ids if index_unique is None else ids + index_unique + key)
        obs = data.obs.copy()
        obs.index = ids
        if label in obs:
            previous = obs.pop(label)
            if previous.isna().any() or not previous.eq(key).all():
                raise ValueError(
                    f"Existing obs[{label!r}] conflicts with {key!r}. Choose another label."
                )
        if bulk is not None:
            obs["psbulk_cells"] = _aggregate.cell_weights(data)
        elif "barcode" not in obs:
            obs["barcode"] = ids
        parts[key] = ad.AnnData(X=counts, obs=obs, var=pd.DataFrame(index=data.var_names))
        refresh |= "allos_total_counts" in data.obs or "allos_total_counts" in data.var

    _names(names[0].append(names[1:]), "joined observation")
    spatial = [data.obsm.get("spatial") for data in datasets.values()]
    if any(x is not None for x in spatial):
        if any(x is None for x in spatial) or len({x.shape[1] for x in spatial}) != 1:
            raise ValueError("Provide matching spatial coordinate dimensions for all libraries.")
        for part, coords in zip(parts.values(), spatial, strict=True):
            part.obsm["spatial"] = np.asarray(coords)

    libraries = iter(parts.values())
    common = next(libraries).var_names
    for data in libraries:
        common = common.intersection(data.var_names, sort=False)
    if join == "inner" and common.empty:
        raise ValueError("No shared transcript IDs for an inner join.")
    if any(len(common) != data.n_vars for data in parts.values()):
        detail = (
            "Absent transcripts are padded with zeros. Check varm['allos_measured'] before comparing usage."
            if join == "outer"
            else "Only shared IDs are retained. Dropping counts can change isoform usage."
        )
        warn(f"Transcript panels differ. {detail}", stacklevel=2)
    if join == "inner":
        # The join parameter also affects obs columns in AnnData. Keep their union.
        columns = pd.Index(dict.fromkeys(k for data in parts.values() for k in data.obs))
        for part in parts.values():
            part.obs = part.obs.reindex(columns=columns)
    result = ad.concat(
        parts, axis=0, join=join, label=label, index_unique=index_unique, fill_value=0
    )
    attach_metadata(result, datasets)
    result.varm["allos_measured"] = pd.DataFrame(
        {key: result.var_names.isin(data.var_names) for key, data in datasets.items()},
        index=result.var_names,
    )
    result.uns.setdefault("allos", {})["concat_label"] = label
    result.layers["counts"] = _genes._integer_counts(result.X).copy()
    if bulk is not None:
        result.uns["allos"]["pseudobulk"] = bulk
        # Each input is an original library, so panel union and intersection agree.
        result.varm["allos_measured_any"] = result.varm["allos_measured"].copy()
        result.obs["psbulk_counts"] = _genes.row_totals(result.layers["counts"])
        # AnnData sorts disjoint categories. Keep the requested contrast direction
        # by appending new categories in input order.
        for key in result.obs.columns.drop(label):
            types = [d.obs[key].dtype for d in datasets.values() if key in d.obs]
            if all(isinstance(t, pd.CategoricalDtype) for t in types):
                levels = list(dict.fromkeys(v for t in types for v in t.categories))
                result.obs[key] = pd.Categorical(
                    result.obs[key], categories=levels, ordered=all(t.ordered for t in types)
                )
    if refresh:
        pp.calculate_qc_metrics(result, inplace=True)
    return result
