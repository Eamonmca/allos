"""Shared rules for count matrices and labels."""

from __future__ import annotations

from collections.abc import Mapping

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

GeneSymbols = str | Mapping[str, str] | pd.Series


def _membership(codes, size):
    """Sparse membership matrix for summing transcript columns or pooling observations."""
    rows = np.flatnonzero(codes >= 0)
    return sparse.csr_matrix(
        (np.ones(len(rows), dtype=np.int64), (rows, codes[rows])), shape=(len(codes), size)
    )


def _check_counts(matrix) -> None:
    """Check all stored values without expanding sparse matrices."""
    if matrix.ndim != 2:
        raise ValueError("Counts must be a two-dimensional matrix of observations × transcripts.")
    if matrix.dtype.kind not in "iuf":
        raise ValueError("Counts must be numeric, real, nonnegative whole numbers.")
    if sparse.issparse(matrix):
        if matrix.format not in {"csr", "csc", "coo"}:
            matrix = matrix.tocoo()
        values = matrix.data
    else:
        if np.ma.isMaskedArray(matrix) and np.ma.is_masked(matrix):
            raise ValueError("Counts must not contain missing entries.")
        values = np.asarray(matrix)
    # Bound temporary arrays even for a large matrix or a non-contiguous view.
    for block in np.nditer(
        values, flags=["external_loop", "buffered", "zerosize_ok"], buffersize=262144, order="K"
    ):
        if block.dtype.kind == "f" and not np.isfinite(block).all():
            raise ValueError("Counts must be finite. Check for NaN or infinity.")
        if (block < 0).any():
            raise ValueError("Counts must be nonnegative.")
        if block.dtype.kind == "f" and (block != np.floor(block)).any():
            raise ValueError(
                "Fractional values found. Select unnormalised whole counts. "
                "Normalised expression and fractional estimates cannot be rounded into counts."
            )


def _valid_key(key):
    return isinstance(key, str) and key.strip() and "/" not in key and key != "_index"


def _names(index: pd.Index, axis: str) -> pd.Index:
    if isinstance(index, pd.MultiIndex):
        raise ValueError(f"{axis} must have a single index of identifiers.")
    if index.hasnans:
        raise ValueError(f"{axis} identifiers must not be missing.")
    names = index.astype(str)
    if not names.is_unique:
        raise ValueError(f"Duplicate {axis} identifiers. Supply unique labels before import.")
    if (names.str.strip() == "").any():
        raise ValueError(f"{axis} identifiers must not be blank.")
    return names


def _metadata(frame: pd.DataFrame | None, labels: pd.Index | None, axis: str) -> pd.DataFrame:
    if labels is not None:
        labels = _names(labels, axis)
    if frame is None:
        if labels is None:
            raise ValueError("Unlabelled counts require indexed obs and var DataFrames.")
        return pd.DataFrame(index=labels)
    if not isinstance(frame, pd.DataFrame):
        raise TypeError(f"{axis} must be a pandas DataFrame indexed by identifier.")
    if not frame.columns.is_unique:
        raise ValueError(f"Duplicate column names in {axis}.")
    result = pd.DataFrame(frame).copy()
    result.index = _names(frame.index, axis)
    if labels is not None:
        if len(labels) != len(result) or not labels.isin(result.index).all():
            raise ValueError(f"{axis} labels must match the count matrix exactly.")
        result = result.reindex(labels)
    return result


def _frame_values(counts: pd.DataFrame):
    sparse_columns = [isinstance(dtype, pd.SparseDtype) for dtype in counts.dtypes]
    if any(sparse_columns):
        if not all(sparse_columns) or any(dtype.fill_value != 0 for dtype in counts.dtypes):
            raise ValueError("A sparse DataFrame must use zero as the fill value in every column.")
        return counts.sparse.to_coo()
    return counts.to_numpy()


def _set_gene_symbols(var: pd.DataFrame, source: GeneSymbols | None) -> None:
    """Resolve symbols on the copied transcript table, without guessing from gene IDs."""
    if source is None:
        source = "gene_symbol"
    if isinstance(source, str):
        if source not in var:
            raise ValueError(
                f"Missing var[{source!r}]. Provide var['gene_symbol'] or pass gene_symbols= "
                "with a symbol column name or a transcript-to-symbol mapping."
            )
        symbols = var[source]
    elif isinstance(source, (Mapping, pd.Series)):
        symbols = source if isinstance(source, pd.Series) else pd.Series(source)
        if not symbols.index.is_unique:
            raise ValueError("gene_symbols must have one entry per transcript ID.")
        symbols = symbols.reindex(var.index)
    else:
        raise TypeError("gene_symbols must be a column name, mapping or transcript-indexed Series.")

    invalid = symbols.astype(object).map(lambda x: not isinstance(x, str) or not x.strip())
    if invalid.any():
        examples = ", ".join(var.index[invalid][:3])
        raise ValueError(
            f"Missing or invalid gene_symbol for {invalid.sum()} transcript(s): {examples}"
        )
    if symbols.str.fullmatch(r"ENS[A-Z]*[GT]\d{11}(?:\.\d+)?").any():
        raise ValueError(
            "Found Ensembl IDs where symbols are required. Pass a gene_symbols mapping."
        )
    if isinstance(source, str) and source == "gene_symbol":
        return
    if "gene_symbol" in var and not var["gene_symbol"].astype(object).equals(
        symbols.astype(object)
    ):
        raise ValueError("Supplied gene_symbols conflict with var['gene_symbol'].")
    var["gene_symbol"] = symbols
    if isinstance(source, str):
        del var[source]


def _set_sample(cells, sample):
    if sample is not None:
        if not isinstance(sample, str) or not sample.strip():
            raise ValueError("sample must be a nonempty string.")
        if "sample" in cells and not cells["sample"].dropna().eq(sample).all():
            raise ValueError("sample conflicts with the existing obs['sample'] labels.")
        cells["sample"] = sample


def from_counts(
    counts: pd.DataFrame | np.ndarray | sparse.spmatrix | sparse.sparray,
    *,
    obs: pd.DataFrame | None = None,
    var: pd.DataFrame | None = None,
    gene_symbols: GeneSymbols | None = None,
    sample: str | None = None,
) -> ad.AnnData:
    """Build a transcript-level AnnData from unnormalised counts.

    Parameters
    ----------
    counts
        Observations by transcripts. A DataFrame supplies both axes and
        determines their order. A NumPy array or SciPy sparse matrix requires
        indexed metadata for both axes in matrix order.
    obs
        Cell, spot or sample metadata, indexed by observation ID.
    var
        Transcript metadata indexed by unique transcript ID, including version
        suffixes. Each transcript needs a nonempty symbol in ``gene_symbol``
        or via ``gene_symbols``. Stable gene IDs in ``gene_id`` are optional.
    gene_symbols
        Column to rename to ``gene_symbol``, or a mapping or Series from exact
        transcript IDs to symbols. For older symbol columns, use
        ``gene_symbols="gene_id"`` only if that column contains names.
    sample
        Optional library label for every observation. Conflicting labels raise
        an error. Original observation IDs are preserved.

    Returns
    -------
    anndata.AnnData
        Independent CSR matrices in ``.layers["counts"]`` and ``.X``. Modifying
        the working matrix ``.X`` leaves the counts layer intact. Input values
        must be finite, nonnegative whole counts.
    """
    return _build(counts, obs=obs, var=var, gene_symbols=gene_symbols, sample=sample)


def _build(counts, *, obs, var, gene_symbols, sample, working=None):
    """Keep the original counts and the working matrix independent."""
    if not isinstance(counts, (pd.DataFrame, np.ndarray)) and not sparse.issparse(counts):
        raise TypeError("Pass a pandas DataFrame, NumPy array or SciPy sparse matrix.")
    if counts.ndim != 2 or 0 in counts.shape:
        raise ValueError("Expected a nonempty two-dimensional count matrix.")
    labelled = isinstance(counts, pd.DataFrame)
    cells = _metadata(obs, counts.index if labelled else None, "obs")
    transcripts = _metadata(var, counts.columns if labelled else None, "var")
    if (len(cells), len(transcripts)) != counts.shape:
        raise ValueError("Counts must have shape (len(obs), len(var)). Check the orientation.")
    _set_gene_symbols(transcripts, gene_symbols)
    _set_sample(cells, sample)
    x = _frame_values(counts) if labelled else counts
    _check_counts(x)
    if x.dtype == np.float16:
        x = x.astype(np.float32)
    result = sparse.csr_matrix(x, copy=True)
    if sparse.issparse(x):
        result.sum_duplicates()
        if result.nnz != x.nnz and x.format in {"csr", "csc", "coo"}:
            raise ValueError(
                "Duplicate sparse coordinates. Resolve repeated entries before import."
            )
    result.eliminate_zeros()
    return ad.AnnData(
        X=result.copy() if working is None else working,
        obs=cells,
        var=transcripts,
        layers={"counts": result},
    )
