"""Sparse transcript MEX readers for wf-single-cell and grouped IsoQuant counts."""

import re
from inspect import signature
from pathlib import Path

import pandas as pd
from anndata import AnnData
from scipy.io import mminfo, mmread
from scipy.sparse import csr_matrix

from ._core import GeneSymbols, _check_counts, from_counts


def _resolve(path: Path) -> Path:
    """Find one unambiguous plain or gzip file, allowing mixed compression."""
    files = [p for p in (path, path.with_name(path.name + ".gz")) if p.is_file()]
    if not files:
        raise FileNotFoundError(f"Missing {path} or {path}.gz")
    if len(files) > 1:
        raise ValueError(f"Found both {path} and {path}.gz. Keep only one.")
    return files[0]


def _labels(path: Path, fields: tuple[str, ...]) -> pd.DataFrame:
    table = pd.read_csv(
        _resolve(path), sep="\t", header=None, dtype=str, na_filter=False, skip_blank_lines=False
    )
    if table.shape[1] > len(fields) or table.isna().any().any() or table.eq("").any().any():
        raise ValueError(f"Expected 1 to {len(fields)} nonempty columns in {path.name}")
    table.columns = list(fields[: table.shape[1]])
    return table


def _mex(matrix: Path, prefix: str = "") -> tuple[csr_matrix, pd.Index, pd.DataFrame]:
    features = _labels(
        matrix.parent / f"{prefix}features.tsv", ("feature_id", "feature_name", "feature_type")
    )
    barcodes = _labels(matrix.parent / f"{prefix}barcodes.tsv", ("barcode",))
    rows, cols, _, storage, field, symmetry = mminfo(str(matrix))
    if storage != "coordinate" or field not in {"integer", "real"} or symmetry != "general":
        raise ValueError("Expected a general coordinate Matrix Market file of numeric counts")
    if (rows, cols) != (len(features), len(barcodes)):
        raise ValueError(
            f"Matrix shape {(rows, cols)} does not match {len(features)} features "
            f"and {len(barcodes)} barcodes"
        )
    # Older supported SciPy versions predate the spmatrix keyword.
    options = {"spmatrix": True} if "spmatrix" in signature(mmread).parameters else {}
    counts = mmread(str(matrix), **options)
    _check_counts(counts)  # Check individual entries before CSR combines duplicate coordinates.
    matrix_csr = csr_matrix(counts.T)
    if matrix_csr.nnz != counts.nnz:
        raise ValueError("Duplicate sparse coordinates in count matrix.")
    return matrix_csr, pd.Index(barcodes["barcode"].array), features


def _check_name(name: str) -> None:
    # Inspect the output kind rather than a dotted sample prefix.
    kind = name.removesuffix(".gz").removesuffix(".matrix.mtx").rsplit(".", 1)[-1]
    excluded = r"genes?|processed|norm(?:ali[sz]ed)?|log1p|tpm|cpm|fpkm|rpkm"
    if re.search(rf"(?:^|[._-])(?:{excluded})(?:$|[._-])", kind, re.IGNORECASE):
        raise ValueError("Expected raw transcript counts. Rejecting gene or normalized output.")


def read_wf_single_cell(
    path: str | Path, *, sample: str | None = None, gene_symbols: GeneSymbols | None = None
) -> AnnData:
    """Read one wf-single-cell raw transcript MEX folder as cells × transcripts.

    Parameters
    ----------
    path
        Directory containing matrix.mtx, features.tsv and barcodes.tsv, optionally
        gzip compressed. Supply transcript counts even if the generic feature
        type says "Gene Expression". Numbers alone cannot establish provenance.
    sample
        Optional sample label stored in obs["sample"]. Barcode suffixes are kept.
    gene_symbols
        Mapping or Series keyed by the resolved transcript IDs, including
        versions. A column name can be supplied if it contains gene symbols.

    Returns
    -------
    AnnData
        Sparse counts with barcodes in obs_names and obs["barcode"]. The first
        feature column supplies var_names unless it is an ONT placeholder such
        as unknown_00000, in which case the second column supplies that ID.
        No gene mapping is inferred. A selected symbol column is renamed
        to gene_symbol and the other feature columns remain in var.
    """
    folder = Path(path)
    _check_name(folder.name)
    counts, names, var = _mex(_resolve(folder / "matrix.mtx"))
    ids = var["feature_id"]
    placeholders = ids.str.fullmatch(r"unknown_\d+")
    if placeholders.any():
        if "feature_name" not in var:
            raise ValueError("Placeholder feature IDs require transcript names in column two")
        if isinstance(gene_symbols, str):
            raise ValueError(
                "Column two supplies transcript IDs for ONT placeholders. "
                "Pass a gene_symbols mapping keyed by those transcript IDs."
            )
        ids = ids.mask(placeholders, var["feature_name"])
    var.index = pd.Index(ids.array)
    obs = pd.DataFrame({"barcode": names}, index=names)
    return from_counts(counts, obs=obs, var=var, sample=sample, gene_symbols=gene_symbols)
