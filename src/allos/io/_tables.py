"""Native wide transcript-count tables, read in bounded row blocks."""

import csv
import gzip
from decimal import Decimal, InvalidOperation
from itertools import islice
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

from ._core import GeneSymbols, _check_counts, _membership, from_counts

_BLOCK_VALUES = 250_000


def _integer(value: str) -> int:
    # Keep 3.0 and scientific notation, without rounding long decimals through float.
    try:
        number = Decimal(value)
    except InvalidOperation as error:
        raise ValueError(f"Invalid count {value!r}") from error
    if not number.is_finite() or number != number.to_integral_value() or number.copy_abs() >= 2**63:
        raise ValueError(f"Expected a finite whole count in int64 range, got {value!r}")
    return int(number)


def _count_block(rows):
    try:
        counts = np.asarray(rows, dtype=np.int64)
    except (ValueError, OverflowError):
        counts = np.asarray([[_integer(value) for value in row] for row in rows], dtype=np.int64)
    _check_counts(counts)
    return sparse.csr_matrix(counts)


def _read_table(path, *, delimiter, fields):
    path = Path(path)
    opener = gzip.open if path.suffix.lower() == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, delimiter=delimiter, strict=True)
        header = next(reader, [])
        if header[: len(fields)] != fields:
            raise ValueError(f"Expected the header to start with {fields}")
        if header == ["junctionId", "nbUmis"]:
            raise ValueError("Expected a junction matrix with cell barcodes, received UMI metrics.")
        if "transcriptId" in fields and header[2:3] == ["nbExons"]:
            fields = [*fields, "nbExons"]
        n = len(fields)
        barcodes = header[n:]
        if not barcodes or any(not name.strip() for name in barcodes):
            raise ValueError("Expected nonempty barcode columns")
        if len(set(header)) != len(header):
            raise ValueError("Duplicate barcode or column name")

        features, blocks = [], []
        block_size = max(1, min(2048, _BLOCK_VALUES // len(barcodes)))
        while rows := list(islice(reader, block_size)):
            if any(len(row) != len(header) for row in rows):
                raise ValueError("Count table row width differs from the header")
            features.extend(row[:n] for row in rows)
            blocks.append(_count_block([row[n:] for row in rows]))

    if blocks:
        counts = sparse.vstack(blocks, format="csr").T.tocsr()
    elif fields == ["junctionId"]:
        counts = sparse.csr_matrix((len(barcodes), 0), dtype=np.int64)
    else:
        raise ValueError("No transcript rows in the count table")
    obs = pd.DataFrame({"barcode": barcodes}, index=barcodes)
    var = pd.DataFrame(features, columns=fields)
    if "nbExons" in var:
        var["nbExons"] = pd.to_numeric(var["nbExons"], errors="raise")
    return counts, obs, var


def read_sicelore(
    path: str | Path, *, sample: str | None = None, gene_symbols: GeneSymbols | None = None
) -> ad.AnnData:
    """Read a plain or gzipped SiCeLoRe isomatrix with cells in columns.

    The tab-separated header starts with ``geneId``, ``transcriptId`` and optionally
    ``nbExons``. By default, ``geneId`` supplies gene symbols and ``transcriptId``
    supplies the index. If ``geneId`` holds stable IDs, pass a transcript-to-symbol
    mapping in ``gene_symbols`` to retain those IDs as ``gene_id``. Supply ``sample``
    to label the library.

    When ``undef`` rows occur, their counts are summed by gene and stored as a
    sparse matrix in ``.obsm["unassigned"]``. Its columns follow the first-seen
    gene order in ``.uns["unassigned_genes"]``. Only assigned transcripts enter ``.X``.
    """
    counts, obs, var = _read_table(path, delimiter="\t", fields=["geneId", "transcriptId"])
    var = var.set_index("transcriptId").rename_axis(None)
    unassigned = var.index == "undef"
    genes = var.loc[unassigned, "geneId"]
    if genes.str.strip().eq("").any():
        raise ValueError("Every undef row needs a geneId")
    if gene_symbols is None:
        gene_symbols = "geneId"
    elif not isinstance(gene_symbols, str):
        var = var.rename(columns={"geneId": "gene_id"})
    if not unassigned.any():
        return from_counts(counts, obs=obs, var=var, sample=sample, gene_symbols=gene_symbols)

    adata = from_counts(
        counts[:, ~unassigned],
        obs=obs,
        var=var.loc[~unassigned],
        sample=sample,
        gene_symbols=gene_symbols,
    )
    codes, labels = pd.factorize(genes, sort=False)
    other = counts[:, unassigned]
    if len(codes) != len(labels):
        # Collapse repeated undef rows within each gene without a dense cells × genes table.
        other = other @ _membership(codes, len(labels))
    adata.obsm["unassigned"] = other
    adata.uns["unassigned_genes"] = labels.tolist()
    return adata


def read_flames(
    path: str | Path, *, sample: str | None = None, gene_symbols: GeneSymbols | None = None
) -> ad.AnnData:
    """Read a plain or gzipped FLAMES transcript_count.csv with cells in columns.

    The first two columns are ``transcript_id`` and ``gene_id``. Transcript IDs
    become ``.var_names``, including novel isoforms. Pass a transcript-to-symbol
    mapping in ``gene_symbols``, or ``"gene_id"`` if this column contains symbols.
    Cell barcodes become ``.obs_names`` and ``.obs["barcode"]``. Supply ``sample`` to
    label the library.
    """
    counts, obs, var = _read_table(path, delimiter=",", fields=["transcript_id", "gene_id"])
    var = var.set_index("transcript_id").rename_axis(None)
    return from_counts(counts, obs=obs, var=var, sample=sample, gene_symbols=gene_symbols)
