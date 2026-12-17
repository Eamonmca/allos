"""Reconcile transcript annotations and align gene-labelled counts after a row join."""

import numpy as np
import pandas as pd
from scipy import sparse

from . import _genes, _proteins
from .transcript_data import COORDINATES, MODELS, SCHEMA


def _reconcile(parts):
    """Check all input IDs, including transcripts absent from an inner join."""
    rows = pd.concat(parts)
    if "gene_id" in rows:
        rows["gene_id"] = rows["gene_id"].mask(rows["gene_id"].eq(""))
    groups = rows.groupby(level=0, sort=False, observed=True)
    conflicts = groups.nunique().gt(1)
    if conflicts.any(axis=None):
        i, j = np.argwhere(conflicts.to_numpy())[0]
        raise ValueError(
            f"Conflicting {conflicts.columns[j]} for transcript {conflicts.index[i]!r}."
        )
    return groups.first().fillna("")


def _attach_unassigned(result, sources, result_codes, result_genes):
    """Resolve labels locally before joining. A symbol can denote different loci across inputs."""
    blocks = []
    for data, codes, genes in sources:
        rows = data.var_names.get_indexer(result.var_names)
        retained = rows >= 0
        source = codes[rows[retained]]
        target = result_codes[retained]
        positions = np.full(len(genes), -1, dtype=np.intp)
        positions[source] = target
        if not np.array_equal(positions[source], target):
            raise ValueError("Cannot split unassigned counts across multiple gene IDs.")
        if "gene_id" in result_genes:
            # A matching transcript in a second library can supply a missing stable ID.
            ids = result_genes["gene_id"].to_numpy()[positions]
            genes = genes.assign(gene_id=np.where(positions >= 0, ids, genes.get("gene_id", "")))
        matrix = _genes.unassigned_counts(data, genes)
        blocks.append(_genes.aggregate(matrix, positions, len(result_genes)))
    result.obsm["unassigned"] = _genes._integer_counts(sparse.vstack(blocks, format="csr"))
    result.uns["unassigned_genes"] = result_genes.index.tolist()


def attach_metadata(result, datasets):
    """Restore Allos metadata on a joined AnnData with observations in dataset order."""
    has_extra = {"unassigned" in data.obsm for data in datasets.values()}
    if len(has_extra) > 1:
        raise ValueError("Provide obsm['unassigned'] for every dataset or omit it from all.")
    assignments, models, sources = [], [], []
    proteins = []
    digest = None
    for data in datasets.values():
        table = None
        if MODELS in data.varm:
            table, matched = _genes.checked_models(data)
            current = data.uns["allos"]["gtf_sha256"]
            if digest is not None and current != digest:
                raise ValueError("Transcript models use different GTF references.")
            digest = current
            models.append(table.loc[matched].astype(object))
        if _proteins.PROTEINS in data.varm:
            if table is None:
                raise ValueError("Protein annotations require transcript models.")
            links = _proteins._table(data)
            proteins.append(links.loc[links["reference_id"].ne("")].astype(object))
        codes, genes = _genes.gene_map(data, table)
        # Resolve IDs before subsetting. An excluded sibling may carry the only known ID.
        tx = genes.iloc[codes].set_axis(data.var_names)
        assignments.append(tx)
        if "unassigned" in data.obsm:
            sources.append((data, codes, genes))

    identity = _reconcile(assignments).loc[result.var_names]
    for key in identity:
        result.var[key] = identity[key]
    if models:
        result.varm[MODELS] = _reconcile(models).reindex(result.var_names, fill_value="")
        result.uns.setdefault("allos", {}).update(
            schema=SCHEMA, coordinates=COORDINATES, gtf_sha256=digest
        )
    if proteins:
        result.varm[_proteins.PROTEINS] = _reconcile(proteins).reindex(
            result.var_names, fill_value=""
        )
        _proteins.restore(result)
    codes, genes = _genes.gene_map(result)
    if sources:
        _attach_unassigned(result, sources, codes, genes)
