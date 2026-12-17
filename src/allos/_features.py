"""Sparse feature matrices with explicit units and transcript membership."""

import json
from array import array
from copy import deepcopy
from typing import Literal
from warnings import warn

import numpy as np
import pandas as pd
from anndata import AnnData
from scipy import sparse

from . import _genes
from .transcript_data import COORDINATES, _junctions


def count_result(cells, counts, var, **metadata):
    """Replace the feature axis while retaining observation order and embeddings."""
    obs = cells if isinstance(cells, pd.DataFrame) else cells.obs
    result = AnnData(X=counts.copy(), layers={"counts": counts}, obs=obs.copy(), var=var)
    if isinstance(cells, AnnData):
        for key, value in cells.obsm.items():
            if key != "unassigned":
                result.obsm[key] = value.copy()
        if "pseudobulk" in cells.uns.get("allos", {}):
            metadata["pseudobulk"] = deepcopy(cells.uns["allos"]["pseudobulk"])
            result.obs["psbulk_counts"] = _genes.row_totals(counts)
        if "spatial" in cells.uns:
            result.uns["spatial"] = deepcopy(cells.uns["spatial"])
    result.uns["allos"] = metadata
    return result


def interval_var(genes, pairs):
    """Use the same gene key and half-open interval for measured and implied counts."""
    var = genes.copy()
    spans = np.asarray(pairs, dtype=np.int64).reshape(-1, 2)
    var["start"], var["end"] = spans.T
    var.index = pd.Index(
        [f"{key}:{a}-{b}" for key, (a, b) in zip(genes.index, spans, strict=True)], dtype=str
    )
    if not var.index.is_unique:
        raise ValueError("Duplicate feature coordinates within a gene.")
    return var


def _membership(models, codes, genes, feature):
    """Index intervals once. Each model contributes once to each exact feature."""
    # Distinct genes may have the same chromosome and strand.
    loci = models[["chrom", "strand"]].assign(code=codes).drop_duplicates().set_index("code")
    if not loci.index.is_unique:
        raise ValueError("Multiple loci for one gene. Check gene IDs, contigs and strands.")
    indices, pointers = array("q"), array("q", [0])
    keys = {}
    for code, encoded in zip(codes, models["intervals"], strict=True):
        exons = json.loads(encoded)["exon"]
        for a, b in exons if feature == "exon" else _junctions(exons):
            indices.append(keys.setdefault((code, a, b), len(keys)))
        pointers.append(len(indices))
    membership = sparse.csr_matrix(
        (np.ones(len(indices), dtype=bool), indices, pointers), shape=(len(models), len(keys))
    )
    gene_rows = np.fromiter((k[0] for k in keys), dtype=np.intp)
    frame = genes.iloc[gene_rows].copy()
    frame[["chrom", "strand"]] = loci.reindex(gene_rows).to_numpy()
    var = interval_var(frame, [(a, b) for _, a, b in keys])
    var["n_transcripts"] = membership.getnnz(axis=0)
    return membership, var


def _panels(adata, matched, result):
    panels = adata.varm.get("allos_measured")
    if panels is None:
        return
    label = adata.uns["allos"].get("concat_label")
    if (
        not isinstance(panels, pd.DataFrame)
        or label not in adata.obs
        or not panels.columns.is_unique
        or not adata.obs[label].isin(panels.columns).all()
        or not all(pd.api.types.is_bool_dtype(d) for d in panels.dtypes)
        or panels.isna().any().any()
    ):
        raise ValueError("Expected boolean varm['allos_measured'] for each source library.")
    # Any absent contributor makes the source's feature total incomplete.
    missing = ~panels.loc[matched].to_numpy(dtype=bool)
    incomplete = result.varm["transcript_membership"] @ missing
    result.varm["allos_measured"] = pd.DataFrame(
        ~incomplete, index=result.var_names, columns=panels.columns
    )
    result.uns["allos"]["concat_label"] = label


def project_counts(
    adata: AnnData,
    feature: Literal["junction", "exon"],
    *,
    gene: str | None = None,
    layer: str = "counts",
) -> AnnData:
    """Project transcript assignments onto exact exons or junctions.

    Select one gene symbol or stable ID, or omit gene to use every modelled
    transcript. Attach models with al.pp.annotate_transcripts first. Each count
    from the named layer contributes once to every feature in its model.
    Identical intervals within a gene are pooled. Overlapping exons with
    different endpoints stay separate. Missing models warn and contribute
    nothing to either feature type.

    Return a new observations × features AnnData. X and layers["counts"] are
    independent CSR matrices. Coordinates in var are zero-based, end-exclusive.
    Columns of the sparse Boolean varm["transcript_membership"] follow
    uns["allos"]["transcript_ids"]. These are implied counts. A transcript
    assignment does not establish that the read covered each feature.
    """
    if feature not in ("junction", "exon"):
        raise ValueError("Choose feature='junction' or 'exon'.")
    table, matched = _genes.checked_models(adata)
    codes, genes = _genes.gene_map(adata, table)
    selected = np.ones(adata.n_vars, dtype=bool)
    if gene is not None:
        selected = codes == _genes.gene_position(genes, gene)
        if not selected.any():
            raise ValueError(f"Unknown gene {gene!r}.")
    keep = selected & matched.to_numpy()
    if not keep.any():
        raise ValueError("No matching transcript models for the selection.")
    counts = sparse.csr_matrix(_genes.count_layer(adata, layer, None if gene is None else selected))
    covered = keep[selected]
    excluded = 0
    if not covered.all():
        excluded = int(counts[:, ~covered].sum())
        warn(
            f"Excluded {excluded} counts from {(~covered).sum()} transcripts without models.",
            stacklevel=2,
        )
        counts = counts[:, covered]
    models = table.loc[keep]
    membership, var = _membership(models, codes[keep], genes, feature)
    result = count_result(
        adata,
        counts @ membership,
        var,
        feature_type=feature,
        coordinates=COORDINATES,
        source="transcript",
        unit="assignment",
        source_layer=layer,
        gtf_sha256=adata.uns["allos"]["gtf_sha256"],
        n_unmodelled_counts=excluded,
        n_unmodelled_transcripts=int((~covered).sum()),
        transcript_ids=models.index.tolist(),
    )
    result.varm["transcript_membership"] = membership.T.tocsr()
    _panels(adata, keep, result)
    return result
