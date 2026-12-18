"""Small Matplotlib panels sharing a transcript axis and group labels."""

from itertools import cycle, islice
from textwrap import fill

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from .._events import models_for
from ._style import INK, ISOFORM_COLORS, MUTED, OTHER, STYLE, _span, contrast, group_colors
from ._tracks import draw_tracks


def _legend(ax, handles, *, title=None, large=False):
    """Keep keys above the data so they never displace group columns."""
    columns = min(4, len(handles))
    # Fit long sample names in the header without moving the data panel.
    if not large and len(handles) > 2:
        label = max(len(h.get_label()) for h in handles)
        available = ax.bbox.width / ax.figure.dpi
        columns = min(columns, max(2, int(available / (0.32 + 0.073 * label))))
    compact = len(handles) > columns * 3
    ax.legend(
        handles=handles,
        loc="center",
        bbox_to_anchor=(0.5, 1 + 0.40 * ax.figure.dpi / ax.bbox.height),
        title=None if compact else title,
        title_fontsize=8.5,
        fontsize=7.5 if compact else 8.5,
        frameon=False,
        borderaxespad=0,
        borderpad=0,
        ncols=columns,
        columnspacing=1.35,
        handlelength=2.7 if large else 1.15,
        handletextpad=0.55,
        labelspacing=1.25 if large else 0.3,
    )


def _key(scale, artist, label, y, height):
    key = scale.inset_axes([0.17, y, 0.12, height])
    cb = scale.figure.colorbar(artist, cax=key)
    cb.outline.set_linewidth(0.35)
    cb.solids.set_rasterized(False)
    key.tick_params(labelsize=8, length=2)
    key.set_title(label, fontsize=8.5, loc="left", pad=7)
    return cb


def _pooled(
    ax,
    scale,
    data,
    width,
    height,
    cmap,
    *,
    sizes=None,
    psi_threshold=None,
    show_percentages=True,
    gex=None,
):
    rows, cols = data.psi.shape
    ax.set_ylim(rows - 0.5, -0.5)
    if sizes is None:
        palette = mpl.colormaps.get_cmap(cmap).with_extremes(bad="#edeff1")
        artist = ax.pcolormesh(
            np.arange(cols + 1) - 0.5,
            np.arange(rows + 1) - 0.5,
            data.psi,
            cmap=palette,
            vmin=0,
            vmax=1,
            edgecolors="face",
            linewidth=0.1,
        )
    else:
        diameter = min(22, 53 * width / cols, 49 * height / rows)
        y, x = np.indices(data.psi.shape)
        artist = ax.scatter(
            x,
            y,
            c=np.ma.masked_invalid(data.psi),
            s=sizes * diameter**2,
            cmap=cmap,
            vmin=0,
            vmax=1,
            edgecolors="#00000044",
            linewidths=0.55,
        )
        handles = [
            Line2D(
                [],
                [],
                marker="o",
                linestyle="none",
                markersize=diameter * np.sqrt(frac),
                markerfacecolor="#9aa7ad",
                markeredgewidth=0,
                label=f"{frac:.0%}",
            )
            for frac in (0.1, 0.5, 1)
        ]
        _legend(ax, handles, title=f"Cells / spots with PSI > {psi_threshold * 100:g}%", large=True)
    for (i, j), value in np.ndenumerate(data.psi):
        if not np.isfinite(value):
            ax.text(j, i, "NA", ha="center", va="center", color=MUTED, fontsize=8)
        elif sizes is None and show_percentages:
            ax.text(j, i, f"{value:.0%}", ha="center", va="center", color=contrast(palette(value)))
    if gex is not None:
        strip = ax.inset_axes([0, 1, 1, 0.09 / height])
        strip.set_axis_off()
        upper = np.nanmax(gex, initial=0) or 1
        band = strip.pcolormesh(gex[None, :], cmap="viridis", vmin=0, vmax=upper)
        cb = _key(scale, band, "GEX\n(CP10k)", 0.62, 0.26)
        cb.set_ticks([0, upper / 2, upper], labels=["0", f"{upper / 2:.3g}", f"{upper:.3g}"])
    y, h = (0.03, 0.26) if gex is not None else (0.2, 0.58)
    _key(scale, artist, "PSI", y, h).set_ticks([0, 0.5, 1], labels=["0", "0.5", "1"])


def _stacked(ax, data, colors, show_percentages):
    ax.set_ylim(0, 1)
    ax.set_yticks([0, 0.5, 1], ["0", "0.5", "1"])
    ax.yaxis.tick_right()
    width = ax.bbox.width / ax.figure.dpi / len(data.groups)
    rows = list(data.psi)
    if data.other is not None:
        rows.append(data.other)
        colors = [*colors, OTHER]
        _legend(ax, [Patch(color=OTHER, label="Other isoforms")])
    bottom = np.zeros(len(data.groups))
    # Stack from the bottom so the top-to-bottom order follows the tracks.
    for values, color in zip(reversed(rows), reversed(colors), strict=True):
        ax.bar(np.arange(len(values)), values, bottom=bottom, color=color, width=0.79)
        if show_percentages:
            for j in np.flatnonzero(values >= 0.07):
                ax.text(
                    j,
                    bottom[j] + values[j] / 2,
                    f"{values[j]:.0%}",
                    color=contrast(mpl.colors.to_rgb(color)),
                    ha="center",
                    va="center",
                    fontsize=min(8, max(6, width * 25)),
                )
        bottom += values
    for j in np.flatnonzero(np.isnan(bottom)):
        ax.text(j, 0.5, "NA", ha="center", va="center", color=MUTED, fontsize=8)


def _violins(ax, data, i, colors, maximum):
    ticks = sorted({0, round(np.sqrt(maximum + 1) - 1), maximum})
    ax.set(ylim=(-0.07 * np.log1p(maximum), np.log1p(maximum) * 1.07))
    ax.set_yticks(np.log1p(ticks), [str(t) for t in ticks])
    for j, color in enumerate(colors):
        counts = data.counts[data.codes == j, i]
        if counts.min() == counts.max():
            ax.scatter(j, np.log1p(counts[0]), s=24, color=color, edgecolors=INK, linewidths=0.45)
        else:
            violin = ax.violinplot(np.log1p(counts), positions=[j], widths=0.8, showextrema=False)
            violin["bodies"][0].set(
                facecolor=color, alpha=0.84, edgecolor="#50606c", linewidth=0.55
            )
            ax.hlines(np.log1p(counts.mean()), j - 0.16, j + 0.16, color=INK, linewidth=1.35)


def _rows(ax, data, colors, *, donors=None, replicate=None):
    n = len(data.ids)
    m = len(colors)
    if donors is not None:
        offsets = np.linspace(-0.25, 0.25, len(donors)) * min(1, (len(donors) - 1) / 2)
        markers = "os^DvP<X"
        if len(donors) <= len(markers):
            handles = [
                Line2D(
                    [],
                    [],
                    marker=markers[k],
                    linestyle="none",
                    markersize=5.5,
                    markerfacecolor=MUTED,
                    markeredgecolor=INK,
                    markeredgewidth=0.4,
                    label=str(name),
                )
                for k, name in enumerate(donors)
            ]
            _legend(ax, handles, title=str(replicate).replace("_", " ").capitalize())
    else:
        _legend(ax, [Line2D([], [], color=INK, linewidth=1.35, label="Mean count")])
        maximum = max(1, int(data.counts[data.codes >= 0].max()))
    for i in range(n):
        row = ax.inset_axes([0, 1 - (i + 0.87) / n, 1, 0.74 / n])
        row.set(xlim=(-0.5, m - 0.5), xticks=[])
        row.spines[:].set_visible(False)
        row.yaxis.tick_right()
        row.tick_params(length=0, labelsize=8)
        if donors is None:
            _violins(row, data, i, colors, maximum)
        else:
            row.set(ylim=(-0.07, 1.07), facecolor="#f2f4f6")
            row.set_yticks([0, 0.5, 1], ["0", "0.5", "1"])
            row.axhline(0.5, color="#bcc5ca", ls=":", lw=0.8)
            for k, (name, values) in enumerate(donors.items()):
                marker = markers[k] if len(donors) <= len(markers) else "o"
                row.scatter(
                    np.arange(m) + offsets[k],
                    values[i],
                    c=colors,
                    label=str(name),
                    marker=marker,
                    s=27,
                    edgecolors=INK,
                    linewidths=0.4,
                    zorder=3,
                )


def render(
    kind,
    adata,
    data,
    gene,
    groupby,
    transcript_data,
    figsize,
    *,
    highlight,
    intron_scale,
    label_event=None,
    **options,
):
    models = models_for(adata, data, gene, transcript_data)
    colors = list(islice(cycle(ISOFORM_COLORS), len(data.ids)))
    colors_by_group = group_colors(adata, groupby, data.groups)
    labels = [
        "\n".join(
            fill(s, 10, break_long_words=False, break_on_hyphens=False) for s in str(g).split("\n")
        )
        for g in data.groups
    ]
    longest = max(len(line) for label in labels for line in label.split("\n"))
    rotate = longest > 11
    bottom = 0.21 + max(label.count("\n") + 1 for label in labels) * 0.15
    if rotate:
        bottom += longest * 0.056
    width = max(2.85, len(labels) * (0.65 if rotate else max(0.54, 0.073 * longest)))
    height = max(1.7, len(data.ids) * 1.02)
    left = max(3.55, 1.37 + 0.08 * max(map(len, data.ids)))
    # Reserve the same space for scales in every plot, including tight SVG exports.
    right, top = 0.9, 0.94
    w, h = left + width + right, height + bottom + top
    compact = False
    if figsize is not None:
        w, h = figsize
        if w <= right or h <= bottom + top:
            raise ValueError("Increase figsize to leave room for the plot and its labels.")
        factor = (w - right) / (left + width)
        width, left = width * factor, left * factor
        # On a narrow page keep the IDs readable and omit the secondary
        # spliced length before sacrificing space for the data columns.
        id_width = _span(data.ids, 8.5)
        compact = left - 0.55 < max(2.16, id_width + 0.58)
        if compact:
            left = max(left, 0.55 + max(2.16, id_width + 0.10))
            width = w - left - right
            if width < 0.18 * len(labels):
                raise ValueError("Increase figsize to fit transcript IDs and data columns.")
            if not rotate and _span(labels, 8.5) + 0.05 > width / len(labels):
                rotate = True
                bottom += _span(labels, 8.5) * 0.71
        height = h - bottom - top
        if height <= 0:
            raise ValueError("Increase figsize to fit the rotated group labels.")
    with mpl.rc_context(STYLE):
        fig = plt.figure(figsize=(w, h), layout="none")
        tracks = fig.add_axes([0.16 / w, bottom / h, (left - 0.55) / w, height / h])
        try:
            draw_tracks(
                tracks,
                gene,
                data.ids,
                models,
                colors,
                highlight,
                intron_scale,
                label_event=label_event,
                compact=compact,
            )
        except Exception:
            plt.close(fig)
            raise
        ax = fig.add_axes([left / w, bottom / h, width / w, height / h])
        ax.spines[:].set_visible(False)
        ax.set(xlim=(-0.5, len(labels) - 0.5), yticks=[])
        ax.set_xticks(
            np.arange(len(labels)),
            labels,
            rotation=45 if rotate else 0,
            ha="right" if rotate else "center",
            rotation_mode="anchor",
        )
        ax.tick_params(axis="x", length=0, pad=10, labelsize=8.5)
        ax.tick_params(axis="y", length=0, pad=4, labelsize=8)
        strip = ax.inset_axes([0, -0.085 / height, 1, 0.055 / height])
        strip.set_axis_off()
        strip.set(xlim=(0, len(labels)), ylim=(0, 1))
        strip.bar(
            np.arange(len(labels)), 1, width=1, align="edge", color=colors_by_group, linewidth=0
        )
        scale = ax.inset_axes([1, 0, (right - 0.14) / width, 1])
        scale.set_axis_off()
        if callable(kind):
            # Additional panels share the transcript axis, labels and group strip.
            try:
                kind(ax, scale, data, colors_by_group, **options)
            except Exception:
                plt.close(fig)
                raise
        elif kind in {"heatmap", "dotplot"}:
            _pooled(ax, scale, data, width, height, **options)
        else:
            scale.text(
                0.61,
                0.5,
                "Counts" if kind == "violin" else "PSI",
                ha="center",
                va="center",
                rotation=90,
            )
            if kind == "stacked_bar":
                _stacked(ax, data, colors, **options)
            else:
                _rows(ax, data, colors_by_group, **options)
    return fig
