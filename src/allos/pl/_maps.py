"""One map renderer and one transcript scale for both strip and row layouts."""

from math import ceil

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from anndata import AnnData
from matplotlib.colors import FuncNorm, LinearSegmentedColormap, ListedColormap, Normalize

from .._coordinates import coordinates, plot_values
from .._density import _positive, weighted_density
from ._spatial import _scanpy
from ._style import INK, ISOFORM_COLORS, MUTED, STYLE, display, observation_unit
from ._tracks import _scale, draw_model, models_for

_MISSING = "#d4d8de"
_LABELS = {
    "counts": "Transcript counts",
    "cp10k": "Counts per 10,000",
    "detection": "Detection",
    "psi": "Isoform usage (PSI)",
    "density": "Relative density",
}


def _colours(values, metric, cmap):
    """Set one normalisation over every panel. Labels always show original units."""
    if cmap is None:
        stops = {
            "counts": ["#e6edf2", "#7ac8ca", "#2188a2", "#24477c", "#24194c"],
            "density": ["#e9edf3", "#94b3dc", "#5853a3", "#ae3779", "#ec7040", "#ffcb5c"],
            "psi": ["#24428c", "#527ac3", "#9d70a4", "#de6176", "#f7ab39"],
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


def _key(fig, artist, label, ticks, labels, **placement):
    bar = fig.colorbar(artist, orientation="horizontal", **placement)
    bar.solids.set_rasterized(False)
    bar.outline.set_visible(False)
    bar.set_ticks(ticks, labels=labels)
    bar.ax.tick_params(length=0, pad=3, labelsize=8, colors=MUTED)
    bar.ax.set_title(label, fontsize=9, pad=5, color=INK)


def _track(ax, tid, color, models, scale, support):
    """Centre the exon midline at y=0, including in the left-hand layout."""
    ax.set(xlim=(0, 1), ylim=(0.5, -0.5))
    ax.set_axis_off()
    model = models.get(tid)
    label_y = -0.35 if scale is not None else -0.06
    ax.text(0, label_y, tid, va="bottom", fontsize=9, color=INK)
    if model is not None:
        length = np.diff(model["exons"], axis=1).sum() / 1000
        ax.text(1, label_y, f"{length:.2f} kb", ha="right", va="bottom", fontsize=8, color=MUTED)
        draw_model(ax, model, color, scale)
    elif scale is not None:
        ax.text(0.5, 0, "No GTF match", color=MUTED, va="center", ha="center", fontsize=8)
    ax.text(0, 0.43 if scale is not None else 0.07, support, color=MUTED, va="top", fontsize=8)


def _heading(fig, gene, models, scale, artist, legend):
    w, h = fig.get_size_inches()
    fig.text(0.2 / w, 1 - 0.28 / h, gene, fontsize=15, fontstyle="italic", va="center")
    if models:
        ends = scale[0]
        chrom = next(iter(models.values()))["chrom"]
        if chrom.isdecimal() or chrom in {"X", "Y", "M", "MT"}:
            chrom = f"chr{chrom}"
        fig.text(
            0.2 / w,
            1 - 0.52 / h,
            f"{chrom}  ·  {(ends[-1] - ends[0]) / 1000:.1f} kb",
            color=MUTED,
            fontsize=8.5,
            va="center",
        )
    length = min(w * 0.40, 2.45)
    cax = fig.add_axes([(w - length - 0.30) / w, 1 - 0.42 / h, length / w, 0.09 / h])
    _key(fig, artist, *legend, cax=cax)


def _span(labels, size):
    """Measure proportional text in inches, including long novel IDs."""
    from matplotlib.font_manager import FontProperties
    from matplotlib.textpath import TextToPath

    font = FontProperties(size=size)
    measure = TextToPath().get_text_width_height_descent
    return max(measure(t, font, ismath=False)[0] for t in labels) / 72


def _layout(gene, ids, layout, scale, aspect, note, figsize):
    """Return a map and track rectangle per transcript, in physical inches."""
    left = layout == "left"
    n = len(ids)
    cols = 1 if left else (2 if n == 4 else min(3, n))
    rows = ceil(n / cols)
    margin, gap = 0.2, 0.34
    strip = 0.96 if scale is not None else 0.46
    label_width = max(3.05, 1.0 + _span(ids, 9))
    side = label_width + gap if left else 0
    panel = 2.55 if left else max(label_width, 3.35 if cols > 1 else 4.15)
    top, bottom = 0.73, 0.38 if note else 0.14
    extra = top + bottom + (rows - 1) * 0.26 + (0 if left else rows * strip)
    fixed = 2 * margin + side + (cols - 1) * gap
    minimum = max(3.8, _span([gene], 15) + 3.2, _span([note], 8) + 0.4)
    width, height = figsize or (max(minimum, fixed + cols * panel), extra + rows * panel / aspect)
    mw, mh = (width - fixed) / cols, (height - extra) / rows
    if mw < (1.45 if left else label_width - 0.23) or mh < 1.15 or width < minimum:
        raise ValueError("Increase figsize to leave room for the maps and transcript labels.")
    fig = plt.figure(figsize=(width, height), layout="none")

    def box(x, y, w, h):
        return [x / width, (height - y - h) / height, w / width, h / height]

    panels = []
    for i in range(n):
        row, col = divmod(i, cols)
        count = min(n - row * cols, cols)
        x = margin + side + (col + (cols - count) / 2) * (mw + gap)
        y = top + row * (mh + 0.26 + (0 if left else strip))
        if left:
            track = box(margin, y + mh / 2 - 0.33, label_width, 0.66)
        else:
            track = box(x, y + strip / 2 - 0.33, mw, 0.66)
            y += strip
        panels.append((track, box(x, y, mw, mh)))
    if note:
        fig.text(0.5, 0.17 / height, note, va="center", ha="center", fontsize=8, color=MUTED)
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
    scale = _scale(models) if models else None
    palette, norm, ticks, labels = _colours(values, metric, cmap)
    legend = (_LABELS[metric], ticks, labels)
    note = "Grey · unavailable" if np.isnan(values).any() else ""
    if metric == "psi":
        n = np.isfinite(values[:, 0]).sum()
        note = f"Gene counts ≥ {min_gene_counts:,}  ·  {n:,} / {len(xy):,}"
        if n < len(xy):
            note += "  ·  Grey = NA" if ax is not None else "  ·  Grey = no estimate"
    # Isolate all Scanpy plotting state, including categorisation and palettes.
    view = AnnData(obs=pd.DataFrame(index=adata.obs_names), obsm={"X_map": xy})
    spatial = basis.removeprefix("X_") == "spatial"
    unit = observation_unit(adata).lower()
    delta = np.ptp(xy, axis=0)
    aspect = np.clip(delta[0] / delta[1], 0.78, 1.6) if delta[1] else 1
    with mpl.rc_context(STYLE):
        if ax is None:
            fig, panels = _layout(gene, data.ids, layout, scale, aspect, note, figsize)
        else:
            fig, panels = ax.figure, [(None, None)]
        axes = []
        try:
            for i, (track, panel) in enumerate(panels):
                tid = data.ids[i]
                if ax is None:
                    valid = np.isfinite(values[:, i])
                    raw = data.counts[valid, i]
                    total = raw.sum()
                    support = (
                        f"{total:,} count{'s' if total != 1 else ''}  ·  "
                        f"{np.count_nonzero(raw):,} / {len(raw):,} {unit}"
                    )
                    if not len(raw):
                        support = f"No eligible {unit}"
                    _track(
                        fig.add_axes(track, label=f"structure-{i}"),
                        tid,
                        ISOFORM_COLORS[i % len(ISOFORM_COLORS)],
                        models,
                        scale,
                        support,
                    )
                    target = fig.add_axes(panel, label=f"map-{i}")
                else:
                    target = ax
                w, h = target.get_window_extent().size / fig.dpi
                area = min(45, (0.62 if spatial else 0.32) * (min(w, h) * 72) ** 2 / len(xy))
                view.obs["value"] = values[:, i]
                sc.pl.embedding(
                    view,
                    basis="map",
                    color="value",
                    ax=target,
                    norm=norm,
                    cmap=palette,
                    na_color=_MISSING,
                    size=area if size is None else size,
                    marker="o",
                    frameon=False,
                    colorbar_loc=None,
                    title="",
                    show=False,
                    save=False,
                )
                artist = target.collections[-1]
                artist.set_rasterized(False)
                target.margins(0.035)
                target.set_aspect("equal", adjustable="box")
                if spatial:
                    target.invert_yaxis()
                axes.append(target)
            if ax is None:
                _heading(fig, gene, models, scale, artist, legend)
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
