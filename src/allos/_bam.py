"""Shared, zero-based half-open alignments for plots and junction counts."""

import re
import warnings
from collections import Counter, defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, field
from numbers import Integral
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy import sparse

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
    scale: float = 1.0


@dataclass(slots=True)
class Route:
    """Map tags to group codes or cell rows in one library."""

    sample: object
    path: Path
    codes: dict[str, int] | None
    sizes: np.ndarray
    original_tags: dict[str, str] = field(default_factory=dict)

    def code_for(self, record, barcode_tag, strip_suffix):
        if self.codes is None:
            return 0
        if not record.has_tag(barcode_tag):
            return None
        tag = str(record.get_tag(barcode_tag))
        key = _SUFFIX.sub("", tag) if strip_suffix else tag
        code = self.codes.get(key)
        if strip_suffix and code is not None and self.original_tags.setdefault(key, tag) != tag:
            raise ValueError(
                f"Distinct BAM barcodes collide after suffix removal in sample {self.sample!r}."
            )
        return code


_SUFFIX = re.compile(r"-[0-9]+$")
DEFAULT_FLAGS = 0xF04  # unmapped, secondary, QC-failed, duplicate or supplementary


def validate_options(barcode_tag, min_mapq, exclude_flags):
    if not isinstance(barcode_tag, str) or not re.fullmatch("[A-Za-z][A-Za-z0-9]", barcode_tag):
        raise ValueError("barcode_tag must be a two-character SAM tag.")
    _nonnegative("min_mapq", min_mapq)
    if min_mapq > 255:
        raise ValueError("min_mapq must be at most 255.")
    flags = DEFAULT_FLAGS if exclude_flags is None else exclude_flags
    _nonnegative("exclude_flags", flags)
    if flags > 65535:
        raise ValueError("exclude_flags must be a 16-bit SAM flag mask.")
    return int(flags) | 4


def passing(record, min_mapq, flags):
    return not record.flag & flags and record.mapping_quality >= min_mapq


def factor(normalization, n_cells):
    if normalization == "raw":
        return 1.0
    if normalization != "per_1000_cells":
        raise ValueError("normalization must be 'raw' or 'per_1000_cells'.")
    if isinstance(n_cells, bool) or not isinstance(n_cells, Integral) or n_cells < 1:
        raise ValueError("per_1000_cells needs a positive integer n_cells.")
    return 1000.0 / n_cells


def _samples(bam, obs, sample_key):
    multiple = isinstance(bam, Mapping)
    if multiple and (not bam or sample_key is None or sample_key not in obs):
        raise ValueError(
            "A BAM mapping needs a nonempty sample map and a matching sample_key column."
        )
    if sample_key is not None and sample_key in obs:
        series = obs[sample_key]
        names = series.dropna().unique()
        if multiple:
            if series.isna().any() or set(names) != set(bam):
                raise ValueError(
                    "BAM keys must match the sample labels exactly. Subset observations first."
                )
            for sample, path in bam.items():
                yield sample, Path(path), np.flatnonzero(series.eq(sample).to_numpy(dtype=bool))
            return
        if len(names) > 1:
            raise ValueError("Multiple samples need a mapping of sample IDs to BAMs or a subset.")
    else:
        names = []
    yield names[0] if len(names) else Path(bam).stem, Path(bam), np.arange(len(obs))


def plans(
    adata,
    bam,
    *,
    groupby=None,
    groups=None,
    sample_key="sample",
    barcode_key=None,
    strip_suffix=False,
    by_cell=False,
):
    """Validate identities before I/O. Codes are global, barcode lookups sample-local."""
    from ._qc import group_index
    from .io._core import _names

    if not isinstance(strip_suffix, bool):
        raise ValueError("strip_suffix must be a boolean.")
    if adata is None:
        if (
            isinstance(bam, Mapping)
            or any(v is not None for v in (groupby, groups, barcode_key))
            or strip_suffix
            or by_cell
        ):
            raise ValueError(
                "Pass cells for barcode matching, groups or a multi-sample BAM mapping."
            )
        return ["All reads"], [Route(Path(bam).stem, Path(bam), None, np.zeros(1, dtype=int))]
    obs = adata if isinstance(adata, pd.DataFrame) else getattr(adata, "obs", None)
    if not isinstance(obs, pd.DataFrame) or not len(obs):
        raise ValueError("Pass AnnData or an observation DataFrame with cells.")
    required = [groupby, barcode_key]
    if sample_key != "sample" or "sample" in obs:
        required.append(sample_key)
    for key in required:
        if key is not None and (key not in obs or not isinstance(obs[key], pd.Series)):
            raise ValueError(f"Missing or ambiguous observation column {key!r}.")
    labels, codes = group_index(SimpleNamespace(obs=obs, n_obs=len(obs)), groupby, groups)
    labels = ["All cells"] if groupby is None else list(labels)
    raw = obs.index if barcode_key is None else pd.Index(obs[barcode_key])
    seen, routes = set(), []
    for sample, path, rows in _samples(bam, obs, sample_key):
        if path.resolve() in seen:
            raise ValueError("The same BAM cannot represent multiple samples.")
        seen.add(path.resolve())
        keys = _names(raw.take(rows), "barcode")
        if strip_suffix:
            keys = _names(keys.str.replace(_SUFFIX, "", regex=True), "barcode")
        local = codes[rows]
        sizes = np.bincount(local[local >= 0], minlength=len(labels))
        routes.append(
            Route(sample, path, dict(zip(keys, rows if by_cell else local, strict=True)), sizes)
        )
    return labels, routes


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


def validate_region(chrom, start, end):
    if not isinstance(chrom, str) or not chrom.strip():
        raise ValueError("chrom must be a nonempty contig name.")
    _nonnegative("start", start)
    _nonnegative("end", end)
    if end <= start:
        raise ValueError("end must be greater than start.")


def _reads(routes, chrom, start, end, barcode_tag, min_mapq, exclude_flags, strip_suffix):
    """Fetch once per library and verify that the queried reference lengths agree."""
    import pysam

    validate_region(chrom, start, end)
    flags = validate_options(barcode_tag, min_mapq, exclude_flags)
    length = None
    no_match, any_match = [], False
    for route in routes:
        if not route.sizes.any() and route.codes is not None:
            continue
        eligible = matched = False
        with pysam.AlignmentFile(route.path, "rb") as source:
            if not source.has_index():
                raise ValueError(f"An indexed BAM is required for sample {route.sample!r}.")
            if chrom not in source.references:
                raise ValueError(f"Contig {chrom!r} is absent from the BAM.")
            size = source.get_reference_length(chrom)
            if length is not None and size != length:
                raise ValueError(f"Different BAM reference lengths for contig {chrom!r}.")
            length = size
            if end > length:
                raise ValueError(f"end exceeds the length of BAM contig {chrom!r}.")
            for record in source.fetch(chrom, start, end):
                if not passing(record, min_mapq, flags):
                    continue
                code = route.code_for(record, barcode_tag, strip_suffix)
                if code is None or code < 0:
                    if not matched and record.get_overlap(start, end):
                        eligible = True
                        matched = code is not None
                    continue
                read = _structure(record, start, end)
                if read.blocks:
                    matched = True
                    yield code, read
        any_match |= matched
        if eligible and not matched:
            no_match.append(route.sample)
    if no_match:
        msg = (
            f"No matching barcodes for BAM tag {barcode_tag!r} in the queried interval "
            f"for samples {no_match}. Check barcode_key and suffixes."
        )
        if not any_match:
            raise ValueError(msg)
        warnings.warn(msg + " Those samples contribute zero reads.", UserWarning, stacklevel=3)


def junction_matrix(
    adata,
    bam,
    chrom,
    start,
    end,
    *,
    barcode_key=None,
    barcode_tag="CB",
    min_mapq=0,
    sample_key="sample",
    strip_suffix=False,
    exclude_flags=None,
):
    """Return a CSR matrix of filtered read counts by cell and sorted intron."""
    _, routes = plans(
        adata,
        bam,
        barcode_key=barcode_key,
        sample_key=sample_key,
        strip_suffix=strip_suffix,
        by_cell=True,
    )
    by_intron = defaultdict(Counter)
    for row, read in _reads(
        routes, chrom, start, end, barcode_tag, min_mapq, exclude_flags, strip_suffix
    ):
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
        (data, indices, indptr), shape=(len(adata), len(introns)), dtype=np.int64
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
    sample_key="sample",
    strip_suffix=False,
    exclude_flags=None,
    normalization="raw",
    max_reads=None,
    random_state=0,
):
    """Pool filtered alignments, matching barcodes within each library.

    Coverage and junction counts include every qualifying alignment. Only the
    displayed read structures are sampled, independently capped per group.
    """
    if max_reads is not None:
        _nonnegative("max_reads", max_reads)
    labels, routes = plans(
        adata,
        bam,
        groupby=groupby,
        groups=groups,
        sample_key=sample_key,
        barcode_key=barcode_key,
        strip_suffix=strip_suffix,
    )
    scales = [factor(normalization, n) for n in np.sum([r.sizes for r in routes], axis=0)]
    rng = np.random.default_rng(random_state)
    tracks = defaultdict(lambda: Track(np.zeros(end - start + 1, dtype=np.int64)))
    for code, read in _reads(
        routes, chrom, start, end, barcode_tag, min_mapq, exclude_flags, strip_suffix
    ):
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
    for track, scale in zip(result.values(), scales, strict=True):
        track.coverage = np.cumsum(track.coverage[:-1])
        if normalization != "raw":
            track.scale = scale
            track.coverage = track.coverage * scale
    return result
