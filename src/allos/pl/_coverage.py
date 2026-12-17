"""Trackplot rendering for Allos. See Zhang et al. (2023), doi:10.1371/journal.pcbi.1011477."""

import logging
import warnings
from collections.abc import Mapping
from numbers import Integral
from types import SimpleNamespace

import matplotlib as mpl
import matplotlib.patheffects as effects
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from trackplot.base.GenomicLoci import GenomicLoci
from trackplot.base.Transcript import Transcript
from trackplot.file.ReadSegments import ReadSegment

from .. import get
from .._coverage import fetch, window
from .._events import models_for
from .._usage import _check_top_n, _select, usage
from ..transcript_data import TranscriptData
from ._scale import _scale, validate_scale
from ._style import MUTED, STYLE, _span, display, group_colors
from ._tracks import differences

# Trackplot sets the font manager's log level at import. Respect the caller's setting.
_logger = logging.getLogger("matplotlib.font_manager")
_level = _logger.level
try:
    from trackplot.plot import plot_annotation, plot_density, plot_igv_like
finally:
    _logger.setLevel(_level)


def _annotation(adata, gene, td, groupby, groups, transcripts, top_n, layer):
    """Keep the same locus and exon union when the displayed transcripts change."""
    if isinstance(adata, TranscriptData):
        if td is not None:
            raise ValueError("Supply TranscriptData only once.")
        td, adata = adata, None
    if isinstance(adata, pd.DataFrame) or adata is None:
        if not isinstance(td, TranscriptData):
            raise TypeError("Gene tracks require transcript_data from al.io.read_gtf().")
        ids = pd.Index(td.get_transcripts_by_gene_id(gene))
        models = {tid: td.arrays(tid) for tid in ids}
        shown = _select(ids, transcripts, "transcripts")
        if transcripts is None and top_n is not None:
            _check_top_n(top_n)
            shown = shown[:top_n]
    else:
        if td is None:
            td = get.transcripts(adata, gene=gene)
        data = usage(
            adata, gene, groupby, groups=groups, transcripts=transcripts, top_n=top_n, layer=layer
        )
        models = models_for(adata, data, gene, td, all_measured=True)
        shown = data.ids
    if not models:
        raise ValueError(
            f"No matching transcript models for {gene!r}. Check the GTF and transcript IDs."
        )
    if len({(m["chrom"], m["strand"]) for m in models.values()}) != 1:
        raise ValueError(f"Multiple loci for {gene!r}. Select a single gene ID.")
    names = {}
    for tid in shown:
        if tid not in models:
            names[tid] = f"{tid} (no GTF match)"
            continue
        info = td.get_transcript_info(tid)
        name = info["transcript_name"]
        if name == "unknown":
            name = tid
        names[tid] = f"{info['gene_symbol'] or gene} | {name}"
    return models, names


def _junctions(ax, track, scale, peak):
    """Match the original Allos arcs. Scale arc height with depth and retain raw read labels."""
    t = np.linspace(0, 1, 101)
    labelled = []
    width, height = ax.get_position().size * ax.figure.get_size_inches() * 72
    for (start, end), count in track.junctions.most_common():
        left, right = np.interp([start, end], *scale)
        amount = count * track.scale
        lw = 0.5 + 1.88 * amount / peak
        (line,) = ax.plot(
            left + t * (right - left), 16 * amount * (t * (1 - t)) ** 2, lw=lw, color="#ba55d3"
        )
        if track.coverage[start - scale[0][0] : end - scale[0][0]].any():
            line.set_path_effects([effects.withStroke(linewidth=lw + 0.86, foreground="white")])
        # Label the best-supported junction first where alternative splice sites nearly coincide.
        mid = (left + right) / 2
        x, y = mid * width, amount * height / (1.26 * peak)
        box = mpl.transforms.Bbox.from_bounds(
            x - 3 * len(str(count)), y, 6 * len(str(count)) + 2, 11
        )
        if any(box.overlaps(other) for other in labelled):
            continue
        labelled.append(box)
        ax.annotate(
            str(count),
            (mid, amount),
            xytext=(0, 1.35),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.45,
            color="#202029",
            bbox=dict(fc="white", ec="none", pad=0.17, alpha=0.94),
            annotation_clip=False,
        )


def _depth(ax, track, scale, region, color, peak, show_junctions):
    # A step track only needs a vertex at each depth change and at the right boundary.
    depth = track.coverage
    sites = np.r_[0, np.flatnonzero(np.diff(depth)) + 1, len(depth)]
    values = np.r_[depth[sites[:-1]], 0]
    # Trackplot queries both strands at every vertex. Reuse the raw array to avoid
    # recomputing a full normalised ReadDepth.plus array on each access.
    plot_density(
        ax,
        data=SimpleNamespace(plus=values, minus=None, strand_aware=False),
        region=region,
        graph_coords=np.interp(sites + scale[0][0], *scale),
        color=color,
        max_used_y_val=peak,
        n_y_ticks=2,
        font_size=8.5,
        show_y_label=False,
        raster=False,
        fill_step="post",
    )
    if show_junctions:
        _junctions(ax, track, scale, peak)
    ax.spines[:].set_visible(False)
    ax.spines["left"].set(visible=True, color="#161922", linewidth=1, bounds=(0, peak))
    ax.set(ylim=(0, 1.26 * peak), xlim=(0, 1), xticks=[])
    ticks = [0, peak / 2, peak]
    ax.set_yticks(ticks, labels=[f"{value:.4g}" for value in ticks])
    ax.tick_params(axis="y", labelsize=8.5, pad=3, width=0.9, length=3.5)


def _reads(ax, track, bam, region, graph, locus, color):
    reads = sorted(track.reads, key=lambda r: (r.junctions, r.blocks[0][0], r.blocks[-1][1]))
    n = len(reads)
    if n:
        # Only the preselected rows below are drawn, including for pooled libraries.
        path = next(iter(bam.values())) if isinstance(bam, Mapping) else bam
        obj = ReadSegment(str(path), region=region)
        # Keep deletion gaps, including one-base gaps that Reads would collapse.
        obj.data = []
        for read in reads:
            blocks = [locus(*pair) for pair in read.blocks]
            obj.data.append(
                SimpleNamespace(
                    start=blocks[0].start,
                    end=blocks[-1].end,
                    exons=blocks,
                    introns=[locus(*pair) for pair in read.junctions],
                    features=[],
                )
            )
        obj.meta = pd.DataFrame({"y_loci": np.arange(n)[::-1], "list_index": range(n)})
        # ReadSegment.get_index changes the global FutureWarning filter.
        with warnings.catch_warnings():
            plot_igv_like(
                ax,
                {"reads": obj},
                graph_coords=graph,
                show_y_label=False,
                exon_color=color,
                intron_color="#657182",
                exon_width=0.245,
                raster=False,
            )
        artist = ax.collections[0]
        artist.set_linewidths(
            [0.36 if np.ptp(p.vertices[:, 1]) == 0 else 0 for p in artist.get_paths()]
        )
    else:
        ax.text(0.5, 0.5, "No reads", transform=ax.transAxes, ha="center", va="center", color=MUTED)
    margin = max(0, 8 - n) / 2
    ax.set(ylim=(n + margin, -margin), xlim=(0, 1))
    ax.set_axis_off()


def _ruler(ax, scale, chrom, strand, intron_scale, normalization):
    ends, x = scale
    a, b = ends[0], ends[-1]
    width = ax.get_position().width * ax.figure.get_figwidth()
    ticks = np.unique(
        np.rint(np.interp(np.linspace(0, 1, 5 if width >= 5 else 3), x, ends)).astype(int)
    )
    ticks = ticks[ticks < b - 1]
    labels = [f"{v + 1:,}" for v in ticks] + [f"{b:,}"]
    ax.set(xlim=(0, 1), ylim=(0, 1), yticks=[], xticks=np.r_[np.interp(ticks, ends, x), 1])
    ax.set_xticklabels(labels)
    ax.spines[:].set_visible(False)
    ax.spines["bottom"].set(visible=True, color="#11141a", linewidth=1)
    ax.tick_params(length=4, width=1, pad=3, labelsize=8.8)
    ax.get_xticklabels()[0].set_ha("left")
    ax.get_xticklabels()[-1].set_ha("right")
    if chrom.isdecimal() or chrom in {"X", "Y", "M", "MT"}:
        chrom = f"chr{chrom}"
    note = "     ·     Introns compressed" if intron_scale != 1 else ""
    if intron_scale == "auto":
        note = "     ·     Adaptive spacing"
    if normalization == "per_1000_cells":
        note += "     ·     Depth per 1,000 cells"
    direction = f"  ({strand.replace('-', '−')})" if strand else ""
    ax.set_xlabel(f"{chrom}:{a + 1:,}–{b:,}{direction}{note}", labelpad=7, fontsize=9.4)


def _models(ax, models, names, region, graph, locus):
    for row, (tid, name) in enumerate(names.items()):
        if tid in models:
            exons = [locus(*pair) for pair in models[tid]["exons"]]
            model = Transcript(
                region.chromosome,
                exons[0].start,
                exons[-1].end,
                region.strand,
                exons,
                transcript=name,
                transcript_id=tid,
            )
            obj = SimpleNamespace(region=region, data=[model], local_domain=None)
            plot_annotation(
                ax,
                obj,
                graph_coords=graph,
                color="#111317",
                exon_width=0.36,
                font_size=9.9,
                raster=False,
                y_loc=row,
            )
            ax.texts[-1].set(ha="right", va="center", x=-0.025, y=row)
        else:
            ax.text(-0.025, row, name, ha="right", va="center", color=MUTED, fontsize=9.9)
    ax.set(xlim=(0, 1), ylim=(len(names) - 0.5, -0.5))
    ax.set_axis_off()


def render(
    kind,
    adata,
    gene,
    bam,
    *,
    groupby,
    groups,
    transcript_data,
    transcripts,
    top_n,
    layer,
    interval,
    sample_key,
    barcode_key,
    barcode_tag,
    strip_suffix,
    exclude_flags,
    min_mapq,
    padding,
    intron_scale,
    highlight,
    palette,
    figsize,
    show,
    bigwig=None,
    normalization="raw",
    max_reads=0,
    random_state=0,
    show_junctions=True,
):
    reads = kind == "read_structures"
    if isinstance(padding, bool) or not isinstance(padding, Integral) or padding < 0:
        raise ValueError("padding must be a non-negative number of bases.")
    validate_scale(intron_scale)
    if reads and max_reads is not None and max_reads == 0:
        raise ValueError("max_reads must be a positive integer or None.")
    if interval is None and gene is not None:
        models, names = _annotation(
            adata, gene, transcript_data, groupby, groups, transcripts, top_n, layer
        )
        spans = differences(models, list(names), highlight)
        scale = _scale(models, intron_scale=intron_scale, padding=padding)
        model = next(iter(models.values()))
        chrom = model["chrom"]
        strand = "+" if model["strand"] == 1 else "-"
        start, end = map(int, scale[0][[0, -1]])
    else:
        chrom, start, end = window(adata, gene, transcript_data, interval, padding)
        if transcripts is not None or highlight:
            raise ValueError("Select a gene for transcript models and highlighting.")
        models, names, spans = {}, {}, []
        scale = (np.array([start, end]), np.array([0.0, 1.0]))
        strand, intron_scale = None, 1
    tracks = fetch(
        adata,
        chrom,
        start,
        end,
        bam=bam,
        bigwig=bigwig,
        sample_key=sample_key,
        strip_suffix=strip_suffix,
        exclude_flags=exclude_flags,
        normalization=normalization,
        groupby=groupby,
        groups=groups,
        barcode_key=barcode_key,
        barcode_tag=barcode_tag,
        min_mapq=min_mapq,
        max_reads=max_reads,
        random_state=random_state,
    )
    labels = list(tracks)
    colors = group_colors(
        adata, None if isinstance(adata, pd.DataFrame) else groupby, labels, palette
    )
    # Convert half-open interval boundaries to Trackplot indices, including the final edge.
    edges = set(scale[0])
    for track in tracks.values():
        for read in track.reads:
            for pair in read.blocks + read.junctions:
                edges.update(pair)
    sites = sorted(edges)
    index = {pos: i for i, pos in enumerate(sites, 1)}
    graph = np.interp(sites, *scale)

    def locus(s, e):
        return GenomicLoci(chrom, index[s], index[e], strand or "+")

    region = locus(start, end)
    peak = max(float(t.coverage.max()) for t in tracks.values())
    if show_junctions and not reads:
        peak = max(
            peak, max(max(t.junctions.values(), default=0) * t.scale for t in tracks.values())
        )
    peak = peak or 1.0
    with mpl.rc_context(STYLE):
        offset = max(37, 19 + 72 * _span([f"{peak:.4g}", f"{peak / 2:.4g}"], 8.5))
        left = max(
            100,
            offset + 13 + 72 * _span(list(map(str, labels)), 10.4),
            30 + 72 * _span(names.values(), 9.9) if names else 0,
        )
        heights = [max(42, len(t.reads) * 3.2) if reads else 55 for t in tracks.values()]
        gap = 10 if reads else 5
        ruler = 12 + sum(heights) + len(labels) * gap + (7 if reads else 12)
        width, height = left + 599, ruler + 55 + 23 * len(names)
        if figsize is None:
            figsize = (width / 72, height / 72)
        else:
            # Margins and annotation text are in points even on a narrower canvas.
            width = 72 * figsize[0]
            if width - left < 240:
                raise ValueError("Increase figsize width to fit the labels and genomic ruler.")
        fig = plt.figure(figsize=figsize, facecolor="white", layout="none")

        def lane(y, h, key):
            return fig.add_axes(
                [left / width, (height - y - h) / height, (width - left - 20) / width, h / height],
                label=key,
            )

        try:
            y = 12
            for i, (label, color, h) in enumerate(zip(labels, colors, heights, strict=True)):
                ax = lane(y, h, f"group-{i}")
                if reads:
                    _reads(ax, tracks[label], bam, region, graph, locus, color)
                else:
                    _depth(ax, tracks[label], scale, region, color, peak, show_junctions)
                fig.text(
                    (left - offset) / width,
                    1 - (y + h * (0.5 if reads else 0.59)) / height,
                    str(label),
                    fontsize=10.4,
                    ha="right",
                    va="center",
                    color="#191b20",
                )
                y += h + gap
            _ruler(lane(ruler - 4, 4, "genome"), scale, chrom, strand, intron_scale, normalization)
            if names:
                _models(
                    lane(ruler + 44, 23 * len(names), "models"), models, names, region, graph, locus
                )
            # Leave every observed depth and alignment unchanged. Mark only the
            # horizontal positions that differ between the displayed GTF models.
            for a, b, secondary in spans or ():
                left_x, right_x = np.interp([a, b], *scale)
                for ax in [*fig.axes[:-2], fig.axes[-1]]:
                    ax.axvspan(
                        left_x,
                        right_x,
                        fc="#e69f00",
                        alpha=0.09 if secondary else 0.22,
                        ec="none",
                        zorder=-2,
                    )
            return display(fig, show, fig.axes)
        except Exception:
            plt.close(fig)
            raise
