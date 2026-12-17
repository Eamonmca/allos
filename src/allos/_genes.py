"""Resolve transcript columns and count sources for gene totals and usage."""

from warnings import warn

import numpy as np
import pandas as pd
from scipy import sparse

from .io._core import _check_counts, _frame_values, _membership
from .transcript_data import COORDINATES, MODELS, SCHEMA


def checked_models(adata):
    """Read the attached annotation only if it still matches the feature axis."""
    if MODELS not in adata.varm:
        raise ValueError("No transcript models. Call al.pp.annotate_transcripts(adata, gtf) first.")
    meta = adata.uns.get("allos", {})
    if (
        not isinstance(meta, dict)
        or meta.get("schema") != SCHEMA
        or meta.get("coordinates") != COORDINATES
        or not meta.get("gtf_sha256")
    ):
        raise ValueError("Missing or unsupported Allos transcript metadata.")
    table = adata.varm[MODELS]
    if not isinstance(table, pd.DataFrame) or not {
        "reference_id",
        "chrom",
        "strand",
        "gene_id",
        "transcript_name",
        "biotype",
        "protein_id",
        "intervals",
    }.issubset(table):
        raise ValueError("Incomplete Allos transcript table.")
    if not adata.var_names.is_unique or "gene_symbol" not in adata.var:
        raise ValueError("Expected unique transcript IDs and var['gene_symbol'].")
    ids = table["reference_id"]
    matched = ids.ne("")
    if ids.isna().any() or not pd.Index(ids[matched]).equals(adata.var_names[matched]):
        raise ValueError("Transcript IDs changed after annotation. Attach the correct GTF again.")
    return table, matched


def _gene_ids(adata, models):
    """Combine declared IDs with matched GTF IDs without dropping novel transcripts."""
    ids = adata.var.get("gene_id")
    if ids is not None:
        ids = ids.astype(object).fillna("")
    if models is None and MODELS in adata.varm:
        models, _ = checked_models(adata)
    if models is None:
        return ids
    reference = models["gene_id"].astype(object).fillna("")
    if ids is None:
        return reference
    if (ids.ne("") & reference.ne("") & ids.ne(reference)).any():
        raise ValueError("Conflicting gene_id in var and the attached transcript models.")
    return ids.where(ids.ne(""), reference)


def check_features(adata, *, allow_gene=False):
    """A read or assignment can contribute to multiple exon or junction columns."""
    meta = adata.uns.get("allos", {})
    if not isinstance(meta, dict):
        raise ValueError("Expected uns['allos'] to be a metadata dictionary.")
    feature = meta.get("feature_type")
    if feature in ("junction", "exon") or (feature == "gene" and not allow_gene):
        raise ValueError(f"Expected transcript counts. This AnnData contains {feature} counts.")


def gene_map(adata, models=None):
    """Map each measured transcript to one gene in first-seen order."""
    check_features(adata)
    if not adata.var_names.is_unique or "gene_symbol" not in adata.var:
        raise ValueError("Expected unique transcript IDs and var['gene_symbol'].")
    symbols = adata.var["gene_symbol"].astype(object)
    if not all(isinstance(s, str) and s.strip() for s in symbols):
        raise ValueError("Every measured transcript needs a nonempty gene_symbol.")

    ids = _gene_ids(adata, models)
    keys = symbols
    if ids is not None:
        if not all(isinstance(i, str) and (not i or i.strip()) for i in ids):
            raise ValueError("Expected gene_id strings or missing values.")
        known = pd.DataFrame({"gene_symbol": symbols, "gene_id": ids})[ids.ne("")].drop_duplicates()
        if known["gene_id"].duplicated().any():
            raise ValueError("Multiple gene symbols for the same gene_id.")
        # A symbol with two loci needs an exact ID for every transcript.
        shared = known.loc[known["gene_symbol"].duplicated(), "gene_symbol"]
        keys = symbols.mask(symbols.isin(shared), ids)
        if keys.eq("").any():
            raise ValueError("Multiple gene IDs for a shared symbol. Fill missing gene_id values.")
        if (known["gene_id"].isin(symbols) & known["gene_id"].ne(known["gene_symbol"])).any():
            raise ValueError("A gene_id conflicts with a different gene symbol.")

    codes, names = pd.factorize(keys, sort=False)
    var = pd.DataFrame({"gene_symbol": symbols[~keys.duplicated()].to_numpy()}, index=names)
    if ids is not None and not known.empty:
        # Keep the one known ID even when only some isoforms have models.
        var["gene_id"] = known.set_index(keys.loc[known.index])["gene_id"].reindex(
            names, fill_value=""
        )
    return codes, var


def _positions(var, names):
    """Resolve either a unique symbol or an exact ID, using -1 for unknown labels."""
    positions = var.index.get_indexer(names)
    if "gene_id" in var:
        if names.isin(var.loc[var["gene_symbol"].duplicated(), "gene_symbol"]).any():
            raise ValueError(
                "Multiple gene IDs for a shared symbol. Select a stable gene ID instead."
            )
        ids = var["gene_id"]
        known = np.flatnonzero(ids.ne(""))
        hits = pd.Index(ids.iloc[known]).get_indexer(names)
        positions[hits >= 0] = known[hits[hits >= 0]]
    return positions


def gene_position(var, gene):
    if not isinstance(gene, str) or not gene.strip():
        raise ValueError("Provide one gene symbol or stable gene ID.")
    return _positions(var, pd.Index([gene]))[0]


def gene_mask(adata, gene, *, models=None):
    codes, var = gene_map(adata, models)
    pos = gene_position(var, gene)
    if pos < 0 and models is None:
        raise ValueError(f"Unknown gene {gene!r}.")
    return codes == pos


def model_ids(adata, measured, gene, td):
    """Match exact transcripts and validate the whole locus before selecting features."""
    ids = measured.intersection(td.transcript_ids, sort=False)
    rows = td._table.loc[ids]
    for key in ("gene_symbol", "gene_id"):
        if key in adata.var:
            observed = adata.var.loc[ids, key].astype(object).fillna("")
            conflict = observed.ne("") & rows[key].ne("") & observed.ne(rows[key])
            if conflict.any():
                raise ValueError(f"Conflicting {key} for transcript {ids[conflict][0]!r}.")
    if (
        rows.loc[rows["gene_id"].ne(""), "gene_id"].nunique() > 1
        or rows["chrom"].nunique() > 1
        or rows["strand"].nunique() > 1
    ):
        raise ValueError(f"Multiple loci for {gene!r}. Select a single gene ID.")
    return ids


def _integer_counts(counts):
    _check_counts(counts)
    # Sparse sum may coalesce duplicate entries in place before widening the dtype.
    values = counts.data if sparse.issparse(counts) else counts
    if values.sum(dtype=np.float64) >= 2**63:
        raise ValueError("Gene counts exceed the supported int64 range.")
    if sparse.issparse(counts) and not counts.has_canonical_format:
        counts = counts.astype(np.int64, copy=True)
        counts.sum_duplicates()
        return counts
    return counts.astype(np.int64, copy=False)


def row_totals(counts):
    """Sum validated counts without changing sparse entries or overflowing narrow dtypes."""
    if sparse.issparse(counts) and not counts.has_canonical_format:
        counts = _integer_counts(counts)
    return np.asarray(counts.sum(axis=1, dtype=np.int64)).ravel()


def count_layer(adata, layer, mask=None):
    """Select columns before validation so a one-gene query stays sparse and local."""
    check_features(adata, allow_gene=True)
    return raw_layer(adata, layer, mask)


def raw_layer(adata, layer, mask=None):
    """Validate a named raw count matrix without assuming a feature type."""
    # Some AnnData versions expose X as layers[None]. Only named layers hold counts.
    if not isinstance(layer, str) or layer not in adata.layers:
        raise ValueError(f"Missing counts layer {layer!r}.")
    matrix = adata.layers[layer]
    return _integer_counts(matrix if mask is None else matrix[:, mask])


def aggregate(counts, codes, n_genes):
    """Sum columns by gene without expanding a sparse observation-by-transcript matrix."""
    return sparse.csr_matrix(counts) @ _membership(codes, n_genes)


def _unassigned_columns(adata, var):
    """Align the two supported SiCeLoRe layouts by labels, never by column order."""
    if "unassigned" not in adata.obsm:
        raise ValueError("No gene-level unassigned counts in obsm['unassigned'].")
    matrix = adata.obsm["unassigned"]
    if isinstance(matrix, pd.DataFrame):
        names = matrix.columns
        if not matrix.index.equals(adata.obs_names):
            raise ValueError("Unassigned counts must follow obs_names.")
    else:
        if "unassigned_genes" not in adata.uns:
            raise ValueError("Missing uns['unassigned_genes'] for unassigned counts.")
        names = pd.Index(adata.uns["unassigned_genes"])
    if (
        len(names) != matrix.shape[1]
        or not names.is_unique
        or not all(isinstance(s, str) and s.strip() for s in names)
    ):
        raise ValueError("Each unassigned column needs one unique, nonempty gene label.")
    codes = _positions(var, names)
    keep = codes >= 0
    if len(np.unique(codes[keep])) != keep.sum():
        raise ValueError("Multiple unassigned columns resolve to the same gene.")
    return names, codes


def unassigned_counts(adata, var):
    """Align the two supported SiCeLoRe layouts by gene labels."""
    _, codes = _unassigned_columns(adata, var)
    matrix = adata.obsm["unassigned"]
    if isinstance(matrix, pd.DataFrame):
        matrix = _frame_values(matrix)
    matrix = sparse.csr_matrix(_integer_counts(matrix))
    keep = codes >= 0
    if not keep.all():
        # Slicing transcript columns leaves obsm untouched. Never restore excluded genes.
        excluded = int(matrix[:, ~keep].sum())
        if excluded:
            warn(
                f"Excluded {excluded} unassigned counts for genes outside the transcript matrix.",
                stacklevel=3,
            )
    return aggregate(matrix, codes, len(var))


def pooled_gene_totals(totals, codes, n_genes):
    """Sum a vector of transcript totals in gene-map order."""
    result = np.zeros(n_genes, dtype=np.int64)
    np.add.at(result, codes, totals)
    return result


def retain_metadata(source, result, mask):
    """Preserve resolved IDs and restrict unassigned columns when whole genes disappear."""
    if mask.all() or (
        "unassigned" not in source.obsm
        and MODELS not in source.varm
        and "gene_id" not in source.var
    ):
        return
    codes, genes = gene_map(source)
    if "gene_id" in genes:
        # An unmodelled transcript can lose the only sibling carrying its gene ID.
        resolved = genes["gene_id"].to_numpy()[codes[mask]]
        if not np.array_equal(resolved, _gene_ids(result, None)):
            result.var["gene_id"] = resolved
    if "unassigned" not in source.obsm:
        return
    matrix = result.obsm["unassigned"]
    frame = isinstance(matrix, pd.DataFrame)
    names, positions = _unassigned_columns(source, genes)
    selected = np.isin(positions, codes[mask])
    if not selected.all():
        if frame:
            result.obsm["unassigned"] = matrix.iloc[:, selected].copy()
        else:
            result.obsm["unassigned"] = matrix[:, selected].copy()
        if not frame or "unassigned_genes" in result.uns:
            result.uns["unassigned_genes"] = names[selected].tolist()
