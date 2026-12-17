"""Coverage queries shared by get and pl. No plotting dependencies."""

from typing import NamedTuple

import numpy as np
import pandas as pd

from ._bam import Track, _nonnegative, read_tracks, validate_region
from .io._bigwig import read_bigwig
from .io._junctions import _locus
from .transcript_data import TranscriptData


class Coverage(NamedTuple):
    """Depth by position and group, plus observed junction counts from a BAM."""

    depth: pd.DataFrame
    junctions: pd.DataFrame


def window(adata, gene, transcript_data, region, padding):
    """Resolve the full measured locus independently of the models selected for display."""
    _nonnegative("padding", padding)
    if region is not None:
        if gene is not None or not isinstance(region, (list, tuple)) or len(region) != 3:
            raise ValueError("Supply a gene or a region=(chrom, start, end), not both.")
        validate_region(*region)
        return tuple(region)
    if not isinstance(gene, str) or not gene.strip():
        raise ValueError("Provide a gene or a region=(chrom, start, end).")
    if isinstance(adata, TranscriptData):
        if transcript_data is not None:
            raise ValueError("Supply TranscriptData only once.")
        transcript_data, adata = adata, None
    td, ids, *_ = _locus(pd.DataFrame() if adata is None else adata, gene, transcript_data)
    locs = [td.arrays(t)["span"] for t in ids]
    return (
        td.get_chromosome(ids[0]),
        max(0, int(min(a for a, b in locs)) - padding),
        int(max(b for a, b in locs)) + padding,
    )


def fetch(
    adata,
    chrom,
    start,
    end,
    *,
    bam,
    bigwig,
    groupby,
    groups,
    sample_key,
    barcode_key,
    barcode_tag,
    strip_suffix,
    min_mapq,
    exclude_flags,
    normalization,
    max_reads=0,
    random_state=0,
):
    """Load tracks in display order. BigWigs have no cell or alignment metadata."""
    if (bam is None) == (bigwig is None):
        raise ValueError("Supply exactly one of bam or bigwig.")
    if bigwig is not None:
        if (
            groupby is not None
            or groups is not None
            or barcode_key is not None
            or sample_key != "sample"
            or barcode_tag != "CB"
            or strip_suffix
            or min_mapq != 0
            or exclude_flags is not None
            or normalization != "raw"
        ):
            raise ValueError(
                "BigWig values are already grouped and scaled. Pass a label-to-path mapping without BAM options."
            )
        frame = read_bigwig(bigwig, chrom, start, end)
        if not np.isfinite(frame.values).all() or (frame.values < 0).any():
            raise ValueError("Coverage tracks require finite non-negative BigWig values.")
        return {key: Track(col.to_numpy()) for key, col in frame.items()}
    return read_tracks(
        None if isinstance(adata, TranscriptData) else adata,
        bam,
        chrom,
        start,
        end,
        groupby=groupby,
        groups=groups,
        sample_key=sample_key,
        barcode_key=barcode_key,
        barcode_tag=barcode_tag,
        strip_suffix=strip_suffix,
        min_mapq=min_mapq,
        exclude_flags=exclude_flags,
        normalization=normalization,
        max_reads=max_reads,
        random_state=random_state,
    )


def coverage(
    adata=None,
    gene=None,
    *,
    bam=None,
    bigwig=None,
    region=None,
    groupby=None,
    groups=None,
    transcript_data=None,
    sample_key="sample",
    barcode_key=None,
    barcode_tag="CB",
    strip_suffix=False,
    min_mapq=0,
    exclude_flags=None,
    normalization="raw",
    padding=60,
) -> Coverage:
    """Retrieve base depth and raw junction counts for a gene or exact genomic region.

    Use an annotated AnnData or pass a barcode-indexed DataFrame and transcript_data.
    With a single bulk BAM, omit observations or pass a standalone TranscriptData.
    An explicit region=(chrom, start, end) uses zero-based half-open coordinates
    without padding. A gene query uses every measured model plus padding per side.

    For multiple libraries, map sample_key labels to indexed BAMs. Match the CB tag
    to obs_names or barcode_key within each sample. strip_suffix removes a trailing
    dash and digits on both sides. Pool matching groups across samples. By default
    exclude unmapped, secondary, supplementary, duplicate and QC-failed reads.
    Set exclude_flags to a SAM mask to change these exclusions. Unmapped reads
    always stay excluded. No UMI deduplication is performed.

    Return depth and junctions DataFrames suitable for al.pl.coverage_tracks.
    normalization="per_1000_cells" scales depth by all labelled cells in each
    pooled group. Junction counts always remain raw. Alternatively pass bigwig
    as a file or a label-to-file mapping to use precomputed depth as stored.
    Its junctions table is empty because a BigWig has no alignment information.
    """
    chrom, start, end = window(adata, gene, transcript_data, region, padding)
    tracks = fetch(
        adata,
        chrom,
        start,
        end,
        bam=bam,
        bigwig=bigwig,
        groupby=groupby,
        groups=groups,
        sample_key=sample_key,
        barcode_key=barcode_key,
        barcode_tag=barcode_tag,
        strip_suffix=strip_suffix,
        min_mapq=min_mapq,
        exclude_flags=exclude_flags,
        normalization=normalization,
    )
    depth = pd.DataFrame(
        {key: track.coverage for key, track in tracks.items()},
        index=pd.RangeIndex(start, end, name="position"),
    )
    junctions = pd.DataFrame(
        [(key, a, b, n) for key, t in tracks.items() for (a, b), n in sorted(t.junctions.items())],
        columns=["group", "start", "end", "count"],
    )
    source = "bam" if bam is not None else "bigwig"
    depth.attrs.update(
        chrom=chrom, source=source, normalization=normalization if bam is not None else "as_stored"
    )
    if normalization == "per_1000_cells":
        depth.attrs["scale"] = {key: t.scale for key, t in tracks.items()}
    junctions.attrs.update(
        chrom=chrom, source=source, unit="read" if bam is not None else "unavailable"
    )
    return Coverage(depth, junctions)
