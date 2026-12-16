"""Small Matplotlib panels sharing a transcript axis and group labels."""

from itertools import cycle, islice
from textwrap import fill

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

from ._tracks import INK, ISOFORM_COLORS, MUTED, draw_tracks, models_for

GROUP_COLORS = (
    "#68b897",
    "#298574",
    "#975995",
    "#68b9df",
    "#2776b1",
    "#f4bd63",
    "#df752f",
    "#c46b87",
)
OTHER = "#c2cbd1"


def _contrast(rgba):
    return "white" if np.dot(rgba[:3], [0.299, 0.587, 0.114]) < 0.54 else "#17171b"


def _key(ax, artist, label, y, height, width):
    key = ax.inset_axes([1 + 0.13 / width, y, 0.09 / width, height])
    cb = ax.figure.colorbar(artist, cax=key)
    cb.outline.set_linewidth(0.35)
    cb.solids.set_rasterized(False)
    key.tick_params(labelsize=8, length=2)
    key.set_title(label, fontsize=8.5, loc="left", pad=7)
    return cb


def _pooled(
    ax,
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
        diameter = min(26, 54 * width / cols, 50 * height / rows)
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
        key = ax.inset_axes([1 + 0.78 / width, 0.03, 0.94 / width, 0.90])
        key.set_axis_off()
        key.set_title(f"Cells / spots\nPSI > {psi_threshold * 100:g}%", fontsize=8.5, pad=2)
        key.set(xlim=(0, 1), ylim=(-0.5, 2.5))
        for i, frac in enumerate([1, 0.5, 0.1]):
            key.scatter(0.26, i, s=frac * diameter**2, color="#a6b0b6", linewidths=0)
            key.text(0.55, i, f"{frac:.0%}", va="center", fontsize=8)
    for (i, j), value in np.ndenumerate(data.psi):
        if not np.isfinite(value):
            ax.text(j, i, "NA", ha="center", va="center", color=MUTED, fontsize=8)
        elif sizes is None and show_percentages:
            ax.text(j, i, f"{value:.0%}", ha="center", va="center", color=_contrast(palette(value)))
    if gex is not None:
        strip = ax.inset_axes([0, 1, 1, 0.09 / height])
        strip.set_axis_off()
        upper = np.nanmax(gex, initial=0) or 1
        band = strip.pcolormesh(gex[None, :], cmap="viridis", vmin=0, vmax=upper)
        cb = _key(ax, band, "GEX\n(CP10k)", 0.62, 0.26, width)
        cb.set_ticks([0, upper / 2, upper], labels=["0", f"{upper / 2:.3g}", f"{upper:.3g}"])
    y, h = (0.03, 0.26) if gex is not None else (0.2, 0.58)
    _key(ax, artist, "PSI", y, h, width).set_ticks([0, 0.5, 1])


def _stacked(ax, data, colors, show_percentages):
    ax.set_ylim(0, 1)
    ax.set_yticks([0, 0.5, 1])
    ax.set_ylabel("PSI")
    ax.yaxis.tick_right()
    ax.yaxis.set_label_position("right")
    rows = list(data.psi)
    if data.other is not None:
        rows.append(data.other)
        colors = [*colors, OTHER]
        ax.legend(
            handles=[Patch(color=OTHER, label="Other")],
            loc="lower left",
            bbox_to_anchor=(1, 1.03),
            frameon=False,
            handlelength=1,
            fontsize=8,
        )
    bottom = np.zeros(len(data.groups))
    for values, color in zip(rows, colors, strict=True):
        ax.bar(np.arange(len(values)), values, bottom=bottom, color=color, width=0.79)
        if show_percentages:
            for j in np.flatnonzero(values >= 0.07):
                ax.text(
                    j,
                    bottom[j] + values[j] / 2,
                    f"{values[j]:.0%}",
                    color=_contrast(mpl.colors.to_rgb(color)),
                    ha="center",
                    va="center",
                    fontsize=8,
                )
        bottom += values
    for j in np.flatnonzero(np.isnan(bottom)):
        ax.text(j, 0.5, "NA", ha="center", va="center", color=MUTED, fontsize=8)


def _violins(ax, data, i, colors, maximum):
    ticks = sorted({0, round(np.sqrt(maximum + 1) - 1), maximum})
    ax.set(ylim=(-0.04 * np.log1p(maximum), np.log1p(maximum) * 1.06))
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


def _rows(ax, data, colors, width, *, donors=None, replicate=None):
    n = len(data.ids)
    m = len(colors)
    if donors is not None:
        offsets = np.linspace(-0.25, 0.25, len(donors)) * min(1, (len(donors) - 1) / 2)
        markers = "os^DvP<X"
    else:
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
            row.set(ylim=(-0.07, 1.07), yticks=[0, 0.5, 1], facecolor="#f2f4f6")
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
            if i == 0 and len(donors) <= len(markers):
                legend = row.legend(
                    loc="lower center",
                    bbox_to_anchor=(0.5, 1),
                    ncols=min(4, len(donors)),
                    title=str(replicate),
                    fontsize=8,
                    title_fontsize=8,
                    frameon=False,
                    handletextpad=0.1,
                )
                for handle in legend.legend_handles:
                    handle.set_facecolor(MUTED)
    ax.text(
        1 + 0.43 / width,
        0.5,
        "PSI" if donors is not None else "Counts",
        va="center",
        ha="center",
        rotation=90,
        transform=ax.transAxes,
    )


def render(kind, adata, data, gene, groupby, transcript_data, figsize, **options):
    models = models_for(adata, data, gene, transcript_data)
    colors = list(islice(cycle(ISOFORM_COLORS), len(data.ids)))
    palette = adata.uns.get(f"{groupby}_colors")
    categories = getattr(adata.obs[groupby].dtype, "categories", None)
    if palette is not None and categories is not None and len(palette) == len(categories):
        group_colors = [palette[categories.get_loc(name)] for name in data.groups]
    else:
        group_colors = list(islice(cycle(GROUP_COLORS), len(data.groups)))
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
    width = max(2.35, len(labels) * (0.65 if rotate else max(0.51, 0.072 * longest)))
    height = max(1.7, len(data.ids) * 1.02)
    left = max(3.55, 1.37 + 0.08 * max(map(len, data.ids)))
    right = {"dotplot": 1.8, "stacked_bar": 0.88, "heatmap": 0.9}.get(kind, 0.61)
    w, h = left + width + right, height + bottom + (0.94 if models or kind == "replicates" else 0.6)
    with mpl.rc_context(
        {
            "font.size": 9,
            "axes.labelsize": 9,
            "axes.labelpad": 6,
            "text.color": INK,
            "axes.labelcolor": INK,
            "ytick.color": INK,
            "xtick.color": INK,
            "axes.titlecolor": INK,
        }
    ):
        fig = plt.figure(figsize=figsize or (w, h), layout="none")
        tracks = fig.add_axes([0.16 / w, bottom / h, (left - 0.55) / w, height / h])
        draw_tracks(tracks, gene, data.ids, models, colors)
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
        ax.tick_params(length=0, pad=8, labelsize=8.5)
        if kind == "stacked_bar":
            _stacked(ax, data, colors, **options)
        else:
            strip = ax.inset_axes([0, -0.06 / height, 1, 0.06 / height])
            strip.set_axis_off()
            strip.set(xlim=(0, len(labels)), ylim=(0, 1))
            strip.bar(
                np.arange(len(labels)), 1, width=1, align="edge", color=group_colors, linewidth=0
            )
            if kind in {"heatmap", "dotplot"}:
                _pooled(ax, data, width, height, **options)
            else:
                _rows(ax, data, group_colors, width, **options)
    return fig
