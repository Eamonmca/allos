"""Observed junction counts in the shared cells by interval representation."""

import re
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pandas as pd
from anndata import AnnData

from .. import _features, _genes
from ..transcript_data import COORDINATES, TranscriptData
from ._core import _metadata, _set_gene_symbols, _set_sample
from ._tables import _read_table


def _sicelore_interval(key):
    # The source names the flanking 1-based exonic bases, including on the minus strand.
    match = re.fullmatch(r"(.+):([0-9]+)-([0-9]+)", key)
    if match:
        gene, left, right = match.groups()
        start, end = int(left), int(right) - 1
        if gene.strip() and 0 < start < end < 2**63:
            return gene, (start, end)
    raise ValueError(f"Expected a SiCeLoRe junctionId GENE:A-B, received {key!r}.")


def read_sicelore_junctions(
    path: str | Path,
    *,
    sample: str | None = None,
    gene_symbols: Mapping[str, str] | pd.Series | None = None,
) -> AnnData:
    """Read a plain or gzipped SiCeLoRe juncmatrix with one column per barcode.

    Each junctionId names a gene and two flanking exonic bases. A-B becomes
    the half-open intron [A, B-1). The original label is kept in var["junction_id"].
    Prefixes are gene symbols by default. For stable IDs, pass a mapping from
    gene prefix to symbol. The file supplies no chromosome or strand.

    Return sparse cells × junctions with the reported per-cell UMI counts.
    SiCeLoRe may match nearby splice sites to reference boundaries. Allos
    performs no further correction, deduplication or transcript assignment.
    """
    counts, obs, table = _read_table(path, delimiter="\t", fields=["junctionId"])
    _set_sample(obs, sample)
    ids = table["junctionId"]
    rows = [_sicelore_interval(key) for key in ids]
    prefixes = pd.Index([name for name, _ in rows], dtype=str)
    genes = pd.DataFrame(index=prefixes)
    if gene_symbols is None:
        genes["gene_symbol"] = prefixes
    else:
        if not isinstance(gene_symbols, (Mapping, pd.Series)):
            raise TypeError("Pass a gene_symbols mapping indexed by gene prefix.")
        genes["gene_id"] = prefixes
    _set_gene_symbols(genes, gene_symbols)
    if gene_symbols is not None:
        # Keep distinct stable IDs as keys where the same symbol denotes multiple loci.
        names = genes.drop_duplicates()["gene_symbol"]
        shared = names[names.duplicated()]
        genes.index = genes["gene_symbol"].mask(genes["gene_symbol"].isin(shared), prefixes)
    var = _features.interval_var(genes, [pair for _, pair in rows])
    var["junction_id"] = ids.to_numpy()
    return _features.count_result(
        obs,
        counts,
        var,
        feature_type="junction",
        coordinates=COORDINATES,
        source="sicelore",
        unit="umi",
    )


def _locus(cells, gene, td):
    """Resolve the gene key before slicing so shared symbols keep their stable IDs."""
    from .. import get

    if td is not None and not isinstance(td, TranscriptData):
        raise TypeError("Pass transcript_data from al.io.read_gtf().")
    if isinstance(cells, AnnData):
        codes, genes = _genes.gene_map(cells)
        pos = _genes.gene_position(genes, gene)
        if pos < 0:
            raise ValueError(f"Unknown gene {gene!r}.")
        key = genes.index[pos]
        symbol = genes.iloc[pos]["gene_symbol"]
        gene_id = genes.iloc[pos].get("gene_id", "")
        if td is None:
            td = get.transcripts(cells, gene=gene)
            ids = td.transcript_ids
        else:
            ids = _genes.model_ids(cells, cells.var_names[codes == pos], gene, td)
    else:
        if td is None:
            raise TypeError("A barcode table requires transcript_data from al.io.read_gtf().")
        ids = td.get_transcripts_by_gene_id(gene)
    if not len(ids):
        raise ValueError(f"No matching transcript models for {gene!r}.")
    rows = td._table.loc[ids]
    if any(rows[k].nunique() != 1 for k in ("chrom", "strand")):
        raise ValueError(f"Multiple loci for {gene!r}. Select a single gene ID.")
    if isinstance(cells, pd.DataFrame):
        if rows["gene_symbol"].nunique() != 1:
            raise ValueError(f"Multiple gene symbols for {gene!r}.")
        symbol = rows.iloc[0].gene_symbol
        if not symbol:
            raise ValueError("The reference needs gene symbols. Supply gene_name_map to read_gtf.")
        shared = td._table.iloc[td._by_symbol[symbol]]["gene_id"].nunique() > 1
        key = gene if shared else symbol
        gene_id = ""
    if not gene_id:
        gene_id = next((gid for gid in rows["gene_id"] if gid), "")
    return td, ids, key, symbol, gene_id


def read_bam_junctions(
    bam: str | Path | Mapping[object, str | Path],
    cells: AnnData | pd.DataFrame,
    gene: str,
    *,
    transcript_data: TranscriptData | None = None,
    barcode_key: str | None = None,
    barcode_tag: str = "CB",
    min_mapq: int = 0,
    exclude_flags: int | None = None,
    sample_key: str = "sample",
    strip_suffix: bool = False,
) -> AnnData:
    """Count exact splice junctions in filtered alignments across one gene locus.

    Supply a transcript AnnData with attached models, or pass transcript_data
    from al.io.read_gtf and an AnnData or barcode-indexed observation table.
    AnnData restricts the locus to measured transcript IDs. To use all
    reference isoforms pass the observation table and transcript_data.
    Select a gene symbol or stable ID. Pass an indexed BAM or a mapping
    from sample IDs to indexed BAMs. Match barcode_tag to the observation index
    or barcode_key within each sample. strip_suffix removes a final -<digits>
    from both sides. Duplicate barcode keys within a library are errors.

    Return cells × observed junctions in input cell order, including empty cells.
    Counts are reads without UMI deduplication. Default exclusions are unmapped,
    secondary, supplementary, duplicate-flagged and QC-failed reads. Use the
    same filters and padding=0 in al.pl.coverage for the corresponding arcs.
    Both ends of the skipped interval must lie inside the reference locus.
    Gene and strand describe this locus. Overlapping genes can contribute reads.
    var["annotated"] marks exact membership in the selected reference models.
    """
    from .._bam import junction_matrix, validate_options

    if not isinstance(gene, str) or not gene.strip():
        raise ValueError("Provide one gene symbol or stable gene ID.")
    if not isinstance(cells, (AnnData, pd.DataFrame)):
        raise TypeError("Pass an AnnData or a barcode-indexed DataFrame as cells.")
    if isinstance(cells, pd.DataFrame):
        cells = _metadata(cells, None, "obs")
    elif not cells.obs_names.is_unique:
        raise ValueError("Expected unique observation IDs.")
    td, ids, key, symbol, gene_id = _locus(cells, gene, transcript_data)
    models = [td.arrays(tid) for tid in ids]
    start = min(model["span"][0] for model in models)
    end = max(model["span"][1] for model in models)
    known = {tuple(pair) for model in models for pair in model["junctions"]}
    row = td._table.loc[ids[0]]
    counts, introns = junction_matrix(
        cells,
        bam,
        row.chrom,
        start,
        end,
        barcode_key=barcode_key,
        barcode_tag=barcode_tag,
        min_mapq=min_mapq,
        exclude_flags=exclude_flags,
        sample_key=sample_key,
        strip_suffix=strip_suffix,
    )
    genes = pd.DataFrame(
        {"gene_symbol": symbol, "gene_id": gene_id, "chrom": row.chrom, "strand": row.strand},
        index=pd.Index([key] * len(introns), dtype=str),
    )
    var = _features.interval_var(genes, introns)
    var["annotated"] = np.asarray([pair in known for pair in introns], dtype=bool)
    return _features.count_result(
        cells,
        counts,
        var,
        feature_type="junction",
        coordinates=COORDINATES,
        source="bam",
        unit="read",
        gtf_sha256=td.gtf_sha256,
        barcode_tag=barcode_tag,
        min_mapq=int(min_mapq),
        exclude_flags=validate_options(barcode_tag, min_mapq, exclude_flags),
        strip_suffix=strip_suffix,
        locus=gene,
        chrom=row.chrom,
        start=start,
        end=end,
    )
