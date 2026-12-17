"""Stream sorted barcode splits and base-resolved coverage into one track directory."""

import re
from contextlib import ExitStack, contextmanager
from numbers import Integral
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from .. import _bam


def _index(path, lengths, threads):
    import pysam

    csi = max(lengths) >= 1 << 29
    index = str(path) + (".csi" if csi else ".bai")
    pysam.index("-@", str(threads), "-c" if csi else "-b", "-o", index, str(path))
    return Path(index).name


@contextmanager
def _ordered_bam(path, scratch, sort, threads):
    """Sort once if needed, without writing beside the original file."""
    import pysam

    with pysam.AlignmentFile(path, "rb", threads=threads) as src:
        declared = src.header.get("HD", {}).get("SO") == "coordinate"
        if sort is False or (sort is None and declared):
            yield src
            return
    ordered = scratch / "sorted.bam"
    pysam.sort(
        "-@", str(threads), "-m", "128M", "-T", str(scratch / "sort"), "-o", str(ordered), str(path)
    )
    with pysam.AlignmentFile(ordered, "rb", threads=threads) as src:
        yield src


def _ordered_records(src):
    # Placed unmapped mates still have coordinates. Unplaced reads come last.
    previous = (-1, -1)
    for record in src:
        tid = record.reference_id
        key = (src.nreferences if tid == -1 else tid, record.reference_start)
        if key < previous:
            raise ValueError("BAM order disagrees with coordinate order. Retry with sort=True.")
        previous = key
        yield record


class _Depth:
    """Sweep block endpoints into constant runs without chromosome-sized arrays."""

    def __init__(self, stack, path, header, factor):
        import pyBigWig

        self.bw = stack.enter_context(pyBigWig.open(str(path), "w"))
        self.bw.addHeader(header)
        self.header, self.factor = header, factor
        self.events = {}
        self.tid = self.cursor = self.depth = self.n_reads = self.next_flush = 0

    def add(self, read):
        tid, pos = read.reference_id, read.reference_start
        if tid < 0 or pos < 0:
            raise ValueError("Mapped alignment without a valid reference position.")
        if tid != self.tid:
            self.finish_until(tid)
        # Later reads cannot affect depth before this start. Keep downstream
        # exon boundaries of earlier spliced reads in the pending set.
        events = self.events
        if len(events) >= 16384 and pos >= self.next_flush:
            self._flush(pos)
            self.next_flush = pos + 16384
        blocks = read.get_blocks()  # M, =, X only. Deletions and introns add no depth.
        if blocks:
            if blocks[-1][1] > self.header[tid][1]:
                raise ValueError("Aligned block extends beyond the reference length.")
            self.n_reads += 1
            for start, stop in blocks:
                events[start] = events.get(start, 0) + 1
                events[stop] = events.get(stop, 0) - 1

    def _flush(self, before=None):
        events = self.events
        keys = sorted(events) if before is None else sorted(p for p in events if p < before)
        chrom, length = self.header[self.tid]
        starts, ends, values = [], [], []
        depth, cursor = self.depth, self.cursor
        for pos in keys:
            delta = events.pop(pos)
            if not delta:
                continue
            if pos > cursor:
                starts.append(cursor)
                ends.append(pos)
                values.append(depth * self.factor)
            depth += delta
            cursor = pos
        if before is None:
            if depth:
                raise ValueError("Unbalanced aligned blocks.")
            if cursor < length:
                starts.append(cursor)
                ends.append(length)
                values.append(0.0)
        if starts:
            self.bw.addEntries([chrom] * len(starts), starts, ends=ends, values=values)
        self.cursor, self.depth = cursor, depth

    def finish_until(self, tid):
        while self.tid < tid:
            self._flush()
            self.tid += 1
            self.cursor = self.depth = self.next_flush = 0


def _component(value):
    clean = re.sub(r"[^\w.-]+", "_", str(value)).strip(".")
    if not clean:
        raise ValueError("Empty filename component after sanitisation.")
    return clean


def _route(
    src,
    folder,
    stems,
    route,
    labels,
    *,
    write_bam,
    normalization,
    n_cells,
    barcode_tag,
    strip_suffix,
    min_mapq,
    flags,
    threads,
):
    import pysam

    header = list(zip(src.references, src.lengths, strict=True))
    bam_header = src.header.to_dict()
    bam_header.setdefault("HD", {})["SO"] = "coordinate"
    bam_header["HD"].pop("SS", None)
    writers, depths, rows = {}, {}, {}
    with ExitStack() as stack:
        for i, stem in stems.items():
            size = int(route.sizes[i]) if route.codes is not None else n_cells
            output = stem + ".bam" if write_bam else None
            bigwig = stem + ".bw" if normalization is not None else None
            if output:
                writers[i] = stack.enter_context(
                    pysam.AlignmentFile(
                        folder / output, "wb", header=bam_header, format_options=[b"level=1"]
                    )
                )
            if bigwig:
                depths[i] = _Depth(stack, folder / bigwig, header, _bam.factor(normalization, size))
            rows[i] = dict(
                sample=route.sample,
                group=labels[i],
                n_cells=size,
                reads=0,
                coverage_reads=None,
                bam=output,
                index=None,
                bigwig=bigwig,
                normalization=normalization,
                min_mapq=min_mapq if bigwig else None,
                exclude_flags=flags if bigwig else None,
            )
        scanned = missing = unmatched = excluded = 0
        for record in _ordered_records(src):
            scanned += 1
            code = route.code_for(record, barcode_tag, strip_suffix)
            if code is None:
                if record.has_tag(barcode_tag):
                    unmatched += 1
                else:
                    missing += 1
                continue
            if code < 0:
                excluded += 1
                continue
            rows[code]["reads"] += 1
            if write_bam:
                writers[code].write(record)
            if depths and _bam.passing(record, min_mapq, flags):
                depths[code].add(record)
        if route.codes is not None and scanned == missing + unmatched:
            raise ValueError(
                f"No matching barcodes for BAM tag {barcode_tag!r} in sample {route.sample!r} "
                f"({missing} missing tags in {scanned} records). Check barcode_key and suffixes."
            )
        for i, depth in depths.items():
            depth.finish_until(len(header))
            rows[i]["coverage_reads"] = depth.n_reads
    for row in rows.values():
        if write_bam:
            row["index"] = _index(folder / row["bam"], src.lengths, threads)
        row.update(
            sample_reads=scanned, missing_tag=missing, unmatched=unmatched, excluded=excluded
        )
    return rows.values()


def _export(
    adata,
    bam,
    out_dir,
    *,
    write_bam,
    bigwig,
    normalization,
    min_mapq,
    exclude_flags,
    threads,
    sort,
    n_cells,
    barcode_tag,
    strip_suffix,
    **selection,
):
    if isinstance(threads, bool) or not isinstance(threads, Integral) or threads < 1:
        raise ValueError("threads must be a positive integer.")
    if sort is not None and not isinstance(sort, bool):
        raise ValueError("sort must be True, False or None.")
    if n_cells is not None:
        if adata is not None:
            raise ValueError("n_cells is inferred from observations when adata is supplied.")
        if isinstance(n_cells, bool) or not isinstance(n_cells, Integral) or n_cells < 1:
            raise ValueError("n_cells must be a positive integer.")
    flags = _bam.validate_options(barcode_tag, min_mapq, exclude_flags)
    if bigwig:
        # Validate before sorting. Grouped tracks infer their cell counts below.
        _bam.factor(normalization, n_cells if adata is None else 1)
    dest = Path(out_dir)
    if dest.is_symlink() or (dest.exists() and (not dest.is_dir() or any(dest.iterdir()))):
        raise FileExistsError(f"Choose a new or empty directory: {dest}")
    labels, routes = _bam.plans(adata, bam, strip_suffix=strip_suffix, **selection)
    seen, jobs = set(), []
    for route in routes:
        stems = {}
        for i, label in enumerate(labels):
            if route.codes is not None and not route.sizes[i]:
                continue
            stem = f"{_component(route.sample)}__{_component(label)}"
            if stem.casefold() in seen:
                raise ValueError(f"Output filename collision for {stem!r}.")
            seen.add(stem.casefold())
            stems[i] = stem
        if stems:
            jobs.append((route, stems))
    if not jobs:
        raise ValueError("No selected cells to export.")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        folder = Path(tmp) / "tracks"
        folder.mkdir()
        rows = []
        for route, stems in jobs:
            with (
                TemporaryDirectory(dir=tmp) as scratch,
                _ordered_bam(route.path, Path(scratch), sort, int(threads)) as src,
            ):
                rows.extend(
                    _route(
                        src,
                        folder,
                        stems,
                        route,
                        labels,
                        write_bam=write_bam,
                        normalization=normalization if bigwig else None,
                        n_cells=n_cells,
                        barcode_tag=barcode_tag,
                        strip_suffix=strip_suffix,
                        min_mapq=min_mapq,
                        flags=flags,
                        threads=threads,
                    )
                )
        result = pd.DataFrame(rows)
        result.to_csv(folder / "manifest.tsv", sep="\t", index=False)
        # Publish only once every BAM, index, BigWig and the manifest are complete.
        folder.rename(dest)
    return result


def split_bam(
    adata,
    *,
    bam,
    out_dir,
    groupby,
    groups=None,
    sample_key="sample",
    barcode_key=None,
    barcode_tag="CB",
    strip_suffix=False,
    bigwig=False,
    normalization="raw",
    min_mapq=0,
    exclude_flags=None,
    threads=1,
    sort=None,
) -> pd.DataFrame:
    """Write coordinate-sorted, indexed BAMs per sample and group in a new or empty directory.

    Use a single path or a sample ID to BAM mapping. Barcodes match the observation
    index or barcode_key within samples. strip_suffix removes a final -<digits>
    on both sides. Every matching alignment keeps its original flags and tags.
    Set bigwig=True to stream coverage in the same pass. Only coverage is filtered
    by min_mapq and exclude_flags. See write_bigwig for depth and sorting options.

    Return the manifest.tsv table with relative filenames and alignment counts.
    Groups with labelled cells but no reads get empty BAMs and zero coverage.
    """
    if adata is None or groupby is None:
        raise ValueError("split_bam requires observations and groupby.")
    if not isinstance(bigwig, bool):
        raise ValueError("bigwig must be True or False.")
    if not bigwig and (normalization != "raw" or min_mapq != 0 or exclude_flags is not None):
        raise ValueError(
            "Coverage options require bigwig=True. Split BAMs keep all matching records."
        )
    return _export(
        adata,
        bam,
        out_dir,
        groupby=groupby,
        groups=groups,
        sample_key=sample_key,
        barcode_key=barcode_key,
        barcode_tag=barcode_tag,
        strip_suffix=strip_suffix,
        write_bam=True,
        bigwig=bigwig,
        normalization=normalization,
        min_mapq=min_mapq,
        exclude_flags=exclude_flags,
        threads=threads,
        sort=sort,
        n_cells=None,
    )


def write_bigwig(
    adata=None,
    *,
    bam,
    out_dir,
    groupby=None,
    groups=None,
    sample_key="sample",
    barcode_key=None,
    barcode_tag="CB",
    strip_suffix=False,
    normalization="raw",
    min_mapq=0,
    exclude_flags=None,
    threads=1,
    sort=None,
    n_cells=None,
) -> pd.DataFrame:
    """Stream base-resolved BigWigs directly from a BAM or a sample ID to BAM mapping.

    With observations, match barcodes as in split_bam and optionally pool by
    groupby. Without observations, use all alignments from one BAM, including
    untagged records. Each sample has its own files. The returned manifest.tsv
    table uses filenames relative to out_dir, which must be new or empty.

    Raw depth counts aligned bases after filtering. Introns and deletions add no
    depth. per_1000_cells scales by 1000 divided by all labelled cells in the
    sample and group, including those with no reads. Supply n_cells only for
    a whole BAM without observations. By default skip unmapped, secondary,
    supplementary, duplicate and QC-failed reads. No UMI deduplication is applied.

    sort=None sorts inputs without a coordinate-sorted header in temporary
    storage. Use sort=True to repair a mislabelled BAM, or sort=False to stream
    and check the existing order. An input index is unnecessary.
    """
    return _export(
        adata,
        bam,
        out_dir,
        groupby=groupby,
        groups=groups,
        sample_key=sample_key,
        barcode_key=barcode_key,
        barcode_tag=barcode_tag,
        strip_suffix=strip_suffix,
        write_bam=False,
        bigwig=True,
        normalization=normalization,
        min_mapq=min_mapq,
        exclude_flags=exclude_flags,
        threads=threads,
        sort=sort,
        n_cells=n_cells,
    )
