"""Shared, zero-based half-open alignment data for depth and read plots."""

import re
from collections import Counter
from dataclasses import dataclass, field
from numbers import Integral
from types import SimpleNamespace

import numpy as np
import pandas as pd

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


def _barcodes(adata, groupby, groups, barcode_key):
    obs = adata if isinstance(adata, pd.DataFrame) else adata.obs
    for key in (groupby, barcode_key):
        if key is not None and not isinstance(obs[key], pd.Series):
            raise ValueError(f"Ambiguous column {key!r} in obs.")
    barcodes = _names(obs.index if barcode_key is None else pd.Index(obs[barcode_key]), "barcode")
    labels, codes = group_index(SimpleNamespace(obs=obs, n_obs=len(obs)), groupby, groups)
    if groupby is None:
        labels = ["All cells"]
    return labels, dict(zip(barcodes, codes, strict=True))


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
            if start < pos and stop < end:
                junctions.append((pos, stop))
        elif op != 2:  # Only D also consumes reference bases.
            continue
        pos = stop
        if pos >= end:
            break
    return Read(tuple(blocks), tuple(junctions))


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
    import pysam

    for key, value in (
        ("start", start),
        ("end", end),
        ("min_mapq", min_mapq),
        ("max_reads", max_reads),
    ):
        if key == "max_reads" and value is None:
            continue
        if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
            raise ValueError(f"{key} must be a non-negative integer.")
    if end <= start:
        raise ValueError("end must be greater than start.")
    if min_mapq > 255:
        raise ValueError("min_mapq must be at most 255.")
    if not isinstance(barcode_tag, str) or not re.fullmatch("[A-Za-z][A-Za-z0-9]", barcode_tag):
        raise ValueError("barcode_tag must be a two-character SAM tag.")

    labels, codes = _barcodes(adata, groupby, groups, barcode_key)
    rng = np.random.default_rng(random_state)
    eligible = matched = False
    with pysam.AlignmentFile(bam, "rb") as source:
        if not source.has_index():
            raise ValueError("An indexed BAM is required.")
        if chrom not in source.references:
            raise ValueError(f"Contig {chrom!r} is absent from the BAM.")
        if end > source.get_reference_length(chrom):
            raise ValueError(f"end exceeds the length of BAM contig {chrom!r}.")
        tracks = [Track(np.zeros(end - start + 1, dtype=np.int64)) for _ in labels]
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
    if eligible and not matched:
        raise ValueError(
            f"No matching barcodes for BAM tag {barcode_tag!r}. Check barcode_key and suffixes."
        )
    for track in tracks:
        track.coverage = np.cumsum(track.coverage[:-1])
    return dict(zip(labels, tracks, strict=True))
