"""Read IsoQuant transcript and transcript-model counts."""

import csv
import gzip
from array import array
from itertools import islice
from pathlib import Path

import pandas as pd
from anndata import AnnData
from scipy.sparse import csr_matrix, vstack

from ._core import GeneSymbols, _check_counts, from_counts
from ._mex import _check_name, _mex
from ._tables import _BLOCK_VALUES, _count_block, _integer


def _from_isoquant(matrix, groups, var, sample, gene_symbols):
    """Split summary rows after validating the full observation-by-feature matrix."""
    features = var.index
    if not features.is_unique or (features.str.strip() == "").any():
        raise ValueError("IsoQuant feature IDs must be nonempty and unique.")
    summary = features.str.startswith("__")
    if summary.all():
        raise ValueError("IsoQuant table has no transcript counts.")
    obs = pd.DataFrame(index=pd.Index(groups))
    if not summary.any():
        return from_counts(matrix, obs=obs, var=var, sample=sample, gene_symbols=gene_symbols)

    totals = matrix[:, summary].toarray()
    _check_counts(totals)
    adata = from_counts(
        matrix[:, ~summary],
        obs=obs,
        var=var.loc[~summary],
        sample=sample,
        gene_symbols=gene_symbols,
    )
    adata.obsm["summary"] = pd.DataFrame(totals, index=adata.obs_names, columns=features[summary])
    return adata


def _read_isoquant_mtx(
    path: Path, *, sample: str | None, gene_symbols: GeneSymbols | None
) -> AnnData:
    """Read PREFIX.matrix.mtx and matching feature and group tables."""
    _check_name(path.name)
    stem = path.name.removesuffix(".gz")
    if not stem.endswith(".matrix.mtx"):
        raise ValueError("Expected an IsoQuant PREFIX.matrix.mtx or PREFIX.matrix.mtx.gz file")
    counts, groups, features = _mex(path, stem.removesuffix("matrix.mtx"))
    var = features.set_index("feature_id").rename_axis(None).filter(items=["feature_name"])
    return _from_isoquant(counts, groups, var, sample, gene_symbols)


def _linear_counts(reader):
    """Encode only observed pairs, retaining identifiers in order of appearance."""
    groups, features = {}, {}
    rows, cols, values = array("q"), array("q"), array("q")
    for feature, group, value in reader:
        rows.append(groups.setdefault(group, len(groups)))
        cols.append(features.setdefault(feature, len(features)))
        values.append(_integer(value))
    if not values:
        raise ValueError("IsoQuant table has no transcript counts.")
    matrix = csr_matrix((values, (rows, cols)), shape=(len(groups), len(features)))
    if matrix.nnz != len(values):  # CSR combines duplicate coordinates, including explicit zeros.
        raise ValueError("Duplicate IsoQuant feature_id and group_id pair.")
    return matrix, list(groups), list(features)


def _wide_counts(reader, groups):
    """Keep only one block of the dense TSV in memory at a time."""
    features, blocks = [], []
    block_size = max(1, min(2048, _BLOCK_VALUES // len(groups)))
    while rows := list(islice(reader, block_size)):
        if any(len(row) != len(groups) + 1 for row in rows):
            raise ValueError("IsoQuant count row width differs from the header.")
        features.extend(row[0] for row in rows)
        blocks.append(_count_block([row[1:] for row in rows]))
    if not blocks:
        raise ValueError("IsoQuant table has no transcript counts.")
    return vstack(blocks, format="csr").T.tocsr(), groups, features


def read_isoquant(
    path: str | Path, *, sample: str | None = None, gene_symbols: GeneSymbols | None = None
) -> AnnData:
    """Read raw IsoQuant transcript counts into a sparse AnnData object.

    Parameters
    ----------
    path
        Plain or gzipped counts TSV, or the grouped ``.matrix.mtx`` file
        alongside its features and barcodes. A TSV can contain one count
        column, a column per group, or the three columns ``feature_id``,
        ``group_id``, ``count``. Omitted pairs in linear tables count as zero.
    sample
        Optional label for ``.obs["sample"]``. For an ungrouped count column,
        also use it as the observation name (default ``"sample"``).
    gene_symbols
        Mapping or Series from exact transcript IDs to gene symbols. Omit
        summary rows. For MEX files, pass ``"feature_name"`` only if that
        column contains gene symbols.

    Returns
    -------
    anndata.AnnData
        Observations by transcripts in input order. Rows prefixed with
        ``__`` are stored by observation in ``.obsm["summary"]`` when present.
    """
    path = Path(path)
    if path.name.endswith((".matrix.mtx", ".matrix.mtx.gz")):
        return _read_isoquant_mtx(path, sample=sample, gene_symbols=gene_symbols)

    kind = path.name.lower().removesuffix(".gz").removesuffix(".tsv").removesuffix(".linear")
    _check_name(kind)
    opener = gzip.open if path.suffix.lower() == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, delimiter="\t", strict=True)
        header = next(reader, [])
        if len(header) < 2 or header[0].removeprefix("#") not in {"feature_id", "transcript_id"}:
            raise ValueError("Expected an IsoQuant feature_id or transcript_id header and counts.")
        if len(header) != len(set(header)) or any(not name.strip() for name in header):
            raise ValueError("IsoQuant column names must be nonempty and unique.")
        groups = header[1:]
        if groups == ["group_id", "count"]:
            matrix, groups, features = _linear_counts(reader)
        else:
            if "group_id" in groups:
                raise ValueError(
                    "Expected feature_id, group_id and count in a linear IsoQuant table."
                )
            for name in groups:
                _check_name(name.strip())
            if groups == ["count"]:
                groups = [sample if sample is not None else "sample"]
            matrix, groups, features = _wide_counts(reader, groups)
    return _from_isoquant(matrix, groups, pd.DataFrame(index=features), sample, gene_symbols)
