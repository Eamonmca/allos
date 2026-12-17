"""One map renderer and one transcript scale for both strip and row layouts."""

from math import ceil

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from anndata import AnnData
from matplotlib.colors import FuncNorm, LinearSegmentedColormap, ListedColormap, Normalize
from matplotlib.lines import Line2D

from .._coordinates import coordinates, plot_values
from .._density import _positive, weighted_density
from .._events import models_for
from ._scale import _scale, validate_scale
from ._spatial import _scanpy
from ._style import GRID, INK, ISOFORM_COLORS, MUTED, STYLE, _span, display, observation_unit
from ._tracks import differences, draw_model

_MISSING = "#b6bac1"
_LABELS = {
    "counts": "Transcript counts",
    "cp10k": "Counts per 10,000",
    "psi": "Isoform usage (PSI)",
    "density": "Relative density",
}


def _colours(values, metric, cmap):
    """Set one normalisation over every panel. Labels always show original units."""
    if cmap is None:
        stops = {
            "detection": ["#e4edf3", "#14658a"],
            "counts": ["#e4edf3", "#5bc6c1", "#12859c", "#204e7c", "#171b4b"],
            "density": ["#e6eef7", "#96b6df", "#5252a2", "#ae296e", "#ed5d39", "#ffbd41"],
            "psi": ["#342065", "#77257c", "#bc386e", "#ee654e", "#ffb53d"],
        }
        cmap = LinearSegmentedColormap.from_list(metric, stops.get(metric, stops["counts"]))
    else:
        cmap = mpl.colormaps.get_cmap(cmap)
    if metric == "detection":
        return (
            ListedColormap([cmap(0.0), cmap(1.0)]),
            Normalize(0, 1),
            [0.25, 0.75],
            ["Undetected", "Detected"],
        )
    if metric in ("psi", "density"):
        ticks = [0, 0.5, 1]
        labels = ["0%", "50%", "100%"] if metric == "psi" else ["0", "0.5", "1"]
        return cmap, Normalize(0, 1), ticks, labels
    peak = np.nanmax(values, initial=0) or 1
    norm = FuncNorm((np.log1p, np.expm1), vmin=0, vmax=peak)
    ticks = norm.inverse(np.linspace(0, 1, 4))
    if metric == "counts":
        ticks = np.unique(np.rint(ticks))
    return cmap, norm, ticks, [f"{v:,.0f}" if metric == "counts" else f"{v:.2g}" for v in ticks]


def _key(fig, artist, metric, ticks, labels, **placement):
    if metric == "detection":
        handles = [
            Line2D([], [], marker="o", linestyle="none", color=artist.cmap(x), markersize=7)
            for x in ticks
        ]
        ax = placement.get("cax", placement.get("ax"))
        if "cax" in placement:
            ax.set_axis_off()
            location = dict(loc="center")
        else:
            location = dict(loc="upper center", bbox_to_anchor=(0.5, -0.07))
        ax.legend(
            handles,
            labels,
            **location,
            ncol=2,
            frameon=False,
            handlelength=0.8,
            handletextpad=0.4,
            columnspacing=1.2,
            fontsize=8.5,
        )
        return
    bar = fig.colorbar(artist, orientation="horizontal", **placement)
    bar.solids.set_rasterized(False)
    # Adjacent polygons can show hairline seams in PDF and SVG viewers.
    bar.solids.set_edgecolor("face")
    bar.solids.set_linewidth(0.35)
    bar.outline.set_visible(False)
    bar.set_ticks(ticks, labels=labels)
    bar.ax.tick_params(length=0, pad=3.5, labelsize=8.5, colors=MUTED)
    bar.ax.set_title(_LABELS[metric], fontsize=9.5, pad=5, color=INK)


def _support(raw, unit, compact=False):
    """Report detection over eligible observations without rounding rare events to zero."""
    n = len(raw)
    if not n:
        return f"No eligible {unit}", ""
    total, detected = raw.sum(), np.count_nonzero(raw)
    pct = f"{detected / n:.0%}"
    if 0 < detected * 100 < n:
        pct = "<1%"
    elif 0 < (n - detected) * 100 < n:
        pct = ">99%"
    if compact:
        return f"{total:,} count{'s' if total != 1 else ''}", f"{pct} of {unit}"
    return (
        f"{total:,} count{'s' if total != 1 else ''}",
        f"Detected in {detected:,}/{n:,} {unit if n != 1 else unit.removesuffix('s')} ({pct})",
    )


def _track(ax, tid, color, models, scale, support, left, spans, compact):
    """Centre the exon midline at y=0, including in the left-hand layout."""
    ax.set(xlim=(0, 1), ylim=(0.5, -0.5))
    ax.set_axis_off()
    model = models.get(tid)
    label_y, y = (-0.48, 0.55) if left else (-0.35, 0.46)
    if scale is None:
        label_y, y = -0.06, 0.07
    ax.text(
        0.5 if compact else 0,
        label_y,
        tid,
        va="bottom",
        fontsize=9.5,
        color=INK,
        ha="center" if compact else "left",
    )
    if model is not None:
        length = np.diff(model["exons"], axis=1).sum() / 1000
        if not compact:
            ax.text(
                1, label_y, f"{length:.2f} kb", ha="right", va="bottom", fontsize=8.5, color=MUTED
            )
        draw_model(ax, model, color, scale, spans=spans)
    elif scale is not None:
        ax.text(0.5, 0, "No GTF match", color=MUTED, va="center", ha="center", fontsize=8.5)
    ax.text(0, y, support[0], va="top", fontsize=8.25, color=INK)
    ax.text(1, y, support[1], va="top", ha="right", fontsize=8.25, color=MUTED)


def _heading(fig, gene, models, scale, artist, legend, intron_scale):
    w, h = fig.get_size_inches()
    length = min(w * 0.46, 2.5)
    right = w - length - 0.36
    title_y = 0.43
    if models:
        ends = scale[0]
        chrom = next(iter(models.values()))["chrom"]
        if chrom.isdecimal() or chrom in {"X", "Y", "M", "MT"}:
            chrom = f"chr{chrom}"
        locus = f"{chrom}  ·  {(ends[-1] - ends[0]) / 1000:.1f} kb"
        if intron_scale != 1:
            locus += "  ·  schematic"
        x = 0.36 + _span([gene], 16)
        # Keep a shared baseline when both labels fit beside the colour scale.
        if x + _span([locus], 9) < right - 0.22:
            y = title_y
        else:
            title_y, x, y = 0.33, 0.2, 0.56
        fig.text(x / w, 1 - y / h, locus, color=MUTED, fontsize=9)
    fig.text(0.2 / w, 1 - title_y / h, gene, fontsize=16, fontstyle="italic")
    cax = fig.add_axes([right / w, 1 - 0.40 / h, length / w, 0.09 / h])
    _key(fig, artist, *legend, cax=cax)


def _layout(gene, ids, layout, scale, aspect, support, note, unavailable, figsize, compact):
    """Return a map and track rectangle per transcript, in physical inches."""
    left = layout == "left"
    n = len(ids)
    cols = 1 if left else (2 if n == 4 else min(3, n))
    rows = ceil(n / cols)
    margin, gap = 0.2, 0.28 if left else 0.35
    strip = 0.94 if scale is not None else 0.44
    label_width = max(
        3.15, 0.95 + _span(ids, 9.5), 0.23 + _span([" ".join(pair) for pair in support], 8.25)
    )
    if compact:
        margin, gap = 0.17, 0.34
        label_width = max(
            1.7, _span(ids, 9.5) + 0.04, _span([" ".join(pair) for pair in support], 8.25) + 0.12
        )
    side = label_width + gap if left else 0
    if left:
        panel = 2.25 if n > 1 else 2.55
    else:
        panel = max(label_width, 2.15 if compact else 3.35 if cols > 1 else 4.15)
    top, bottom = 0.77, 0.37 if note else 0.10
    row_gap = 0.14 if left else 0.20
    extra = top + bottom + (rows - 1) * row_gap + (0 if left else rows * strip)
    fixed = 2 * margin + side + (cols - 1) * gap
    minimum = max(3.8, _span([gene], 16) + 3.4, _span([note], 8.5) + 0.7)
    width, height = figsize or (max(minimum, fixed + cols * panel), extra + rows * panel / aspect)
    mw, mh = (width - fixed) / cols, (height - extra) / rows
    if mw < (1.45 if left else label_width - 0.08) or mh < 1.15 or width < minimum:
        raise ValueError("Increase figsize to leave room for the maps and transcript labels.")
    fig = plt.figure(figsize=(width, height), layout="none")

    def box(x, y, w, h):
        return [x / width, (height - y - h) / height, w / width, h / height]

    def divider(y):
        fig.add_artist(
            Line2D(
                [margin / width, 1 - margin / width],
                [1 - y / height] * 2,
                transform=fig.transFigure,
                lw=0.65,
                color=GRID,
            )
        )

    if not compact:
        divider(0.69)
    panels = []
    for i in range(n):
        row, col = divmod(i, cols)
        count = min(n - row * cols, cols)
        x = margin + side + (col + (cols - count) / 2) * (mw + gap)
        y = top + row * (mh + row_gap + (0 if left else strip))
        if left:
            track = box(margin, y + mh / 2 - 0.37, label_width, 0.74)
            if row:
                divider(y - row_gap / 2)
        else:
            track = box(x, y + (0 if compact else strip / 2 - 0.33), mw, 0.66)
            y += strip
        pad = 0.15 if compact and not left else 0
        panels.append((track, box(x - pad, y, mw + 2 * pad, mh)))
    if unavailable:
        swatch = Line2D([], [], linestyle="none", marker="o", color=_MISSING, markersize=6)
        fig.legend(
            [swatch],
            [note],
            loc="center",
            bbox_to_anchor=(0.5, 0.18 / height),
            handlelength=0.8,
            handletextpad=0.55,
            fontsize=8.5,
            labelcolor=MUTED,
            frameon=False,
        )
    elif note:
        fig.text(0.5, 0.18 / height, note, va="center", ha="center", fontsize=8.5, color=MUTED)
    return fig, panels


def render(
    adata,
    gene,
    *,
    basis,
    metric,
    min_gene_counts,
    groupby,
    transcript_data,
    transcripts,
    top_n,
    layer,
    layout,
    show_transcripts,
    cmap,
    size,
    figsize,
    ax,
    show,
    highlight,
    intron_scale,
    compact=False,
    density=None,
):
    if layout not in ("above", "left"):
        raise ValueError("layout must be 'above' or 'left'.")
    if size is not None:
        size = _positive(size, "size")
    sc = _scanpy()
    xy = coordinates(adata, basis)
    data, values = plot_values(
        adata,
        gene,
        metric=metric,
        groupby=groupby,
        layer=layer,
        min_gene_counts=min_gene_counts,
        top_n=top_n,
        transcripts=transcripts,
    )
    if density is not None:
        missing = np.isnan(values)
        values = weighted_density(xy, np.where(missing, 0, values), **density)
        values[missing] = np.nan
        values /= np.nanmax(values, initial=0) or 1
        metric = "density"

    if ax is not None and (len(data.ids) > 1 or figsize is not None):
        raise ValueError("Pass ax with one transcript and omit figsize.")
    models = (
        models_for(adata, data, gene, transcript_data) if show_transcripts and ax is None else {}
    )
    validate_scale(intron_scale)
    spans = differences(models, data.ids, highlight)
    scale = _scale(models, intron_scale=intron_scale) if models else None
    palette, norm, ticks, labels = _colours(values, metric, cmap)
    legend = (metric, ticks, labels)
    unit = observation_unit(adata).lower()
    unavailable = np.isnan(values).any()
    note = ""
    if metric == "psi":
        n = np.isfinite(values[:, 0]).sum()
        note = f"{n:,} / {len(xy):,} {unit}  ·  Gene counts ≥ {min_gene_counts:,}"
    if unavailable:
        key = "No estimate" if ax is None else "Grey = NA"
        note = f"{key}    ·    {note}" if note else key
    # Isolate all Scanpy plotting state, including categorisation and palettes.
    view = AnnData(obs=pd.DataFrame(index=adata.obs_names), obsm={"X_map": xy})
    spatial = basis.removeprefix("X_") == "spatial"
    lo, hi = xy.min(axis=0), xy.max(axis=0)
    delta = hi - lo
    aspect = np.clip(delta[0] / delta[1], 0.78, 1.6) if delta[1] else 1
    with mpl.rc_context(STYLE):
        if ax is None:
            support = [
                _support(counts[np.isfinite(colours)], unit, compact)
                for counts, colours in zip(data.counts.T, values.T, strict=True)
            ]
            fig, panels = _layout(
                gene, data.ids, layout, scale, aspect, support, note, unavailable, figsize, compact
            )
        else:
            fig, panels = ax.figure, [(None, None)]
        axes = []
        try:
            for i, (track, panel) in enumerate(panels):
                tid = data.ids[i]
                if ax is None:
                    _track(
                        fig.add_axes(track, label=f"structure-{i}"),
                        tid,
                        ISOFORM_COLORS[i % len(ISOFORM_COLORS)],
                        models,
                        scale,
                        support[i],
                        layout == "left",
                        spans,
                        compact,
                    )
                    target = fig.add_axes(panel, label=f"map-{i}")
                else:
                    target = ax
                w, h = target.get_window_extent().size / fig.dpi
                short = min(w, h) * 72
                area = size or min(45, (0.65 if spatial else 0.36) * short**2 / len(xy))
                view.obs["value"] = values[:, i]
                sc.pl.embedding(
                    view,
                    basis="map",
                    color="value",
                    ax=target,
                    norm=norm,
                    cmap=palette,
                    na_color=_MISSING,
                    size=area,
                    marker="o",
                    frameon=False,
                    colorbar_loc=None,
                    title="",
                    show=False,
                    save=False,
                )
                artist = target.collections[-1]
                artist.set_rasterized(False)
                # Pad both dimensions by the same physical distance, even on thin sections.
                diameter = np.sqrt(area)
                padding = max(0.035, 0.5 * diameter / max(short - diameter, 1)) * delta.max()
                if padding:
                    target.update_datalim([lo - padding, hi + padding])
                    target.margins(0)
                target.set_aspect("equal", adjustable="box")
                if spatial:
                    target.yaxis.set_inverted(True)
                axes.append(target)
            if ax is None:
                _heading(fig, gene, models, scale, artist, legend, intron_scale)
            else:
                ax.set_title(f"{gene}  ·  {data.ids[0]}", fontsize=9)
                _key(fig, artist, *legend, ax=ax, shrink=0.72, aspect=26, pad=0.14)
                if note:
                    ax.text(
                        0.5,
                        -0.02,
                        note,
                        ha="center",
                        va="top",
                        transform=ax.transAxes,
                        fontsize=8,
                        color=MUTED,
                    )
            return display(fig, show, axes)
        except Exception:
            if ax is None:
                plt.close(fig)
            raise
