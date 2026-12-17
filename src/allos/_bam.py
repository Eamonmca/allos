"""Shared, zero-based half-open alignments for plots and junction counts."""

import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from numbers import Integral
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy import sparse

from ._qc import group_index
from .io._core import _names

Interval = tuple[int, int]


@dataclass(frozen=True, slots=True)
class Read:
    blocks: tuple[Interval, ...]
    junctions: tuple[Interval, ...]


@dataclass
class Track:
    coverage: np.ndarray
    junctions: Counter[Interval] = field(default_factory=Counter)
    reads: list[Read] = field(default_factory=list)
    n_reads: int = 0


def _barcodes(adata, barcode_key, groupby=None):
    obs = adata if isinstance(adata, pd.DataFrame) else adata.obs
    for key in (groupby, barcode_key):
        if key is not None and not isinstance(obs[key], pd.Series):
            raise ValueError(f"Ambiguous column {key!r} in obs.")
    barcodes = _names(obs.index if barcode_key is None else pd.Index(obs[barcode_key]), "barcode")
    return obs, barcodes


def _structure(record, start, end):
    """Keep aligned bases and visible splice junctions. Deletions leave gaps only."""
    blocks, junctions = [], []
    pos = record.reference_start
    for op, length in record.cigartuples or ():
        stop = pos + length
        if op in (0, 7, 8):  # M, =, X
            left, right = max(pos, start), min(stop, end)
            if left < right:
                # Insertions and adjacent match operations do not break a block.
                if blocks and blocks[-1][1] == left:
                    left = blocks.pop()[0]
                blocks.append((left, right))
        elif op == 3:  # N
            if start < pos < stop < end:
                junctions.append((pos, stop))
        elif op != 2:  # Only D also consumes reference bases.
            continue
        pos = stop
        if pos >= end:
            break
    return Read(tuple(blocks), tuple(junctions))


def _nonnegative(key, value):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
        raise ValueError(f"{key} must be a non-negative integer.")


def _reads(bam, chrom, start, end, codes, barcode_tag, min_mapq):
    """Yield the cell or group code and visible structure of each matching read."""
    import pysam

    _nonnegative("start", start)
    _nonnegative("end", end)
    _nonnegative("min_mapq", min_mapq)
    if end <= start:
        raise ValueError("end must be greater than start.")
    if min_mapq > 255:
        raise ValueError("min_mapq must be at most 255.")
    if not isinstance(barcode_tag, str) or not re.fullmatch("[A-Za-z][A-Za-z0-9]", barcode_tag):
        raise ValueError("barcode_tag must be a two-character SAM tag.")

    eligible = matched = False
    with pysam.AlignmentFile(bam, "rb") as source:
        if not source.has_index():
            raise ValueError("An indexed BAM is required.")
        if chrom not in source.references:
            raise ValueError(f"Contig {chrom!r} is absent from the BAM.")
        if end > source.get_reference_length(chrom):
            raise ValueError(f"end exceeds the length of BAM contig {chrom!r}.")
        for record in source.fetch(chrom, start, end):
            if record.flag & 0x904 or record.mapping_quality < min_mapq:
                continue  # Unmapped, secondary, supplementary or below threshold.
            code = codes.get(record.get_tag(barcode_tag)) if record.has_tag(barcode_tag) else None
            if code is None or code < 0:
                if not matched and record.get_overlap(start, end):
                    eligible = True
                    matched = code is not None  # Known barcode in an excluded group.
                continue
            read = _structure(record, start, end)
            if not read.blocks:
                continue
            matched = True
            yield code, read
    if eligible and not matched:
        raise ValueError(
            f"No matching barcodes for BAM tag {barcode_tag!r}. Check barcode_key and suffixes."
        )


def junction_matrix(
    adata, bam, chrom, start, end, *, barcode_key=None, barcode_tag="CB", min_mapq=0
):
    """Return a CSR matrix of primary read counts by cell and sorted intron."""
    _, barcodes = _barcodes(adata, barcode_key)
    codes = {barcode: row for row, barcode in enumerate(barcodes)}
    by_intron = defaultdict(Counter)
    for row, read in _reads(bam, chrom, start, end, codes, barcode_tag, min_mapq):
        for intron in read.junctions:
            by_intron[intron][row] += 1

    introns = sorted(by_intron)
    data, indices, indptr = [], [], [0]
    for intron in introns:
        counts = by_intron.pop(intron)
        data.extend(counts.values())
        indices.extend(counts)
        indptr.append(len(data))
    matrix = sparse.csc_matrix(
        (data, indices, indptr), shape=(len(barcodes), len(introns)), dtype=np.int64
    )
    return matrix.tocsr(), introns


def read_tracks(
    adata,
    bam,
    chrom,
    start,
    end,
    *,
    groupby=None,
    groups=None,
    barcode_key=None,
    barcode_tag="CB",
    min_mapq=0,
    max_reads=None,
    random_state=0,
):
    """Fetch once, pooling primary alignments by exact barcode matches.

    Coverage and junction counts include every qualifying alignment. Only the
    displayed read structures are sampled, independently capped per group.
    """
    if max_reads is not None:
        _nonnegative("max_reads", max_reads)
    obs, barcodes = _barcodes(adata, barcode_key, groupby)
    labels, groups_by_row = group_index(SimpleNamespace(obs=obs, n_obs=len(obs)), groupby, groups)
    if groupby is None:
        labels = ["All cells"]
    codes = dict(zip(barcodes, groups_by_row, strict=True))
    rng = np.random.default_rng(random_state)
    tracks = defaultdict(lambda: Track(np.zeros(end - start + 1, dtype=np.int64)))
    for code, read in _reads(bam, chrom, start, end, codes, barcode_tag, min_mapq):
        track = tracks[code]
        track.n_reads += 1
        track.junctions.update(read.junctions)
        for left, right in read.blocks:
            track.coverage[left - start] += 1
            track.coverage[right - start] -= 1
        # Reservoir sampling keeps memory bounded without bias towards earlier starts.
        if max_reads is None or track.n_reads <= max_reads:
            track.reads.append(read)
        elif max_reads:
            slot = rng.integers(track.n_reads)
            if slot < max_reads:
                track.reads[slot] = read
    result = {label: tracks[code] for code, label in enumerate(labels)}
    for track in result.values():
        track.coverage = np.cumsum(track.coverage[:-1])
    return result
