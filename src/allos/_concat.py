"""Combine independent transcript count libraries along the observation axis."""

from collections.abc import Mapping
from typing import Literal
from warnings import warn

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

from . import _genes, pp
from ._concat_metadata import attach_metadata
from .io._core import _names


def _valid_key(key):
    return isinstance(key, str) and key.strip() and "/" not in key and key != "_index"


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

    Return fresh sparse raw counts in X and an independent layers["counts"].
    Keep obs annotations, gene assignments, compatible GTF models, unassigned
    counts and common spatial coordinates. Other layers, embeddings, graphs and
    per-library analysis results are omitted. Inputs are never modified.
    """
    if not isinstance(datasets, Mapping) or len(datasets) < 2:
        raise ValueError("Provide a mapping of at least two named datasets.")
    if join not in ("outer", "inner"):
        raise ValueError("join must be 'outer' or 'inner'.")
    if not _valid_key(label) or label == "barcode" or label.startswith("allos_"):
        raise ValueError("Choose a nonempty label distinct from barcode and Allos QC columns.")
    if index_unique is not None and not isinstance(index_unique, str):
        raise ValueError("index_unique must be a string or None.")
    parts, names = {}, []
    refresh = False
    for key, data in datasets.items():
        if not _valid_key(key) or not isinstance(data, ad.AnnData):
            raise ValueError("Use nonempty H5AD-safe dataset names and AnnData values.")
        if "allos_measured" in data.varm:
            raise ValueError("Pass original libraries together to preserve transcript membership.")
        if not data.n_obs or not data.n_vars:
            raise ValueError(f"{key!r} needs observations and transcripts.")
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
        if "barcode" not in obs:
            obs["barcode"] = ids
        counts = sparse.csr_matrix(_genes.count_layer(data, layer))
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
    if refresh:
        pp.calculate_qc_metrics(result, inplace=True)
    return result
