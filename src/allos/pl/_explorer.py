"""Per-observation and pseudobulk views using the shared Allos count and track machinery."""

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from .. import _aggregate
from .._coordinates import coordinates, plot_values
from .._density import _positive
from .._events import models_for
from .._qc import _check_min_counts
from .._usage import _dense, usage
from ._render import _key, render
from ._style import GRID, INK, ISOFORM_COLORS, MUTED, STYLE, _span, clean_axis, observation_unit
from ._tracks import draw_tracks


def _individual(adata):
    if "pseudobulk" in adata.uns.get("allos", {}):
        raise ValueError("This plot requires individual cells or spots. Use the original AnnData.")


def _cells(ax, scale, data, colors, *, psi, per_group, cmap, unit):
    rows = len(data.ids)
    ax.set_ylim(rows - 0.5, -0.5)
    ax.set_title(f"PSI   ·   eligible {unit} per group", fontsize=9.5, pad=23)
    eligible = np.isfinite(psi[:, 0])
    for j in range(len(data.groups)):
        block = psi[(data.codes == j) & eligible]
        n = len(block)
        ax.annotate(
            f"{n:,}",
            (j, 1),
            xycoords=("data", "axes fraction"),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
            color=MUTED,
            fontsize=8,
        )
        if not n:
            ax.axvspan(j - 0.48, j + 0.48, color=GRID, lw=0)
            ax.text(j, (rows - 1) / 2, "NA", ha="center", va="center", color=MUTED, fontsize=8)
            continue
        order = np.argsort(block[:, 0], kind="stable")
        ranks = np.linspace(0, n - 1, min(n, per_group)).round().astype(int)
        selected = order[ranks] if per_group > 1 else order[[n // 2]]
        mesh = ax.pcolormesh(
            np.linspace(j - 0.48, j + 0.48, len(selected) + 1),
            np.arange(rows + 1) - 0.5,
            block[selected].T,
            vmin=0,
            vmax=1,
            cmap=cmap,
            linewidth=0,
        )
    _key(scale, mesh, "PSI", 0.2, 0.58).set_ticks([0, 0.5, 1], labels=["0", "0.5", "1"])


def isoform_cell_heatmap(
    adata,
    gene,
    groupby,
    *,
    transcripts=None,
    top_n=2,
    min_counts=1,
    per_group=48,
    groups=None,
    layer="counts",
    transcript_data=None,
    highlight=False,
    intron_scale="auto",
    label_event=None,
    figsize=None,
    cmap="magma",
) -> Figure:
    """Plot individual cells or spots sorted within each group by the first transcript's PSI.

    Each column is one observation. Select up to per_group evenly spaced ranks
    (the middle rank for one). Numbers above the groups count all eligible
    observations before sampling. Require at least min_counts across the gene,
    including hidden transcripts. Incomplete panels are excluded. NA denotes
    a group with no eligible observations.
    """
    _individual(adata)
    if groupby is None:
        raise ValueError("Isoform plots require a groupby column.")
    _check_min_counts(min_counts)
    if isinstance(per_group, bool) or not isinstance(per_group, (int, np.integer)) or per_group < 1:
        raise ValueError("per_group must be a positive integer.")
    data, psi = plot_values(
        adata,
        gene,
        groupby=groupby,
        groups=groups,
        metric="psi",
        transcripts=transcripts,
        top_n=top_n,
        layer=layer,
        min_gene_counts=min_counts,
    )
    if not ((data.codes >= 0) & np.isfinite(psi[:, 0])).any():
        raise ValueError("No observations pass min_counts with a complete transcript panel.")
    return render(
        _cells,
        adata,
        data,
        gene,
        groupby,
        transcript_data,
        figsize,
        highlight=highlight,
        intron_scale=intron_scale,
        label_event=label_event,
        psi=psi,
        per_group=per_group,
        cmap=cmap,
        unit=observation_unit(adata).lower(),
    )


def _bars(ax, scale, data, colors, *, values, labels, replicate, unit):
    title = "Mean across replicates" if replicate else "Pooled expression"
    ax.set_title(f"{title}   ·   {unit}", fontsize=9.5, pad=16)
    n = len(data.ids)
    maximum = float(values.max()) or 1.0
    for i in range(n):
        row = ax.inset_axes([0, 1 - (i + 0.87) / n, 1, 0.74 / n])
        row.set(xlim=ax.get_xlim(), xticks=[], ylim=(0, maximum * 1.1))
        clean_axis(row)
        row.yaxis.tick_right()
        row.set_yticks([0, maximum / 2, maximum], ["0", f"{maximum / 2:,.3g}", f"{maximum:,.3g}"])
        for j, color in enumerate(colors):
            v = values[labels == j, i]
            row.bar(j, v.mean(), color=color, width=0.72, alpha=0.72 if replicate else 1)
            if replicate:
                x = np.linspace(-0.2, 0.2, len(v)) if len(v) > 1 else np.zeros(1)
                row.scatter(
                    j + x,
                    v,
                    s=14,
                    c=INK,
                    edgecolor="white",
                    linewidths=0.5,
                    clip_on=False,
                    zorder=3,
                )


def _expression_values(adata, data, groupby, replicate, unit, layer, library_key):
    if unit not in ("Counts", "CPM", "log2(CPM + 1)"):
        raise ValueError("Use Counts, CPM or log2(CPM + 1).")
    panels = adata.varm.get("allos_measured")
    if panels is not None:
        sources = adata.obs[adata.uns["allos"]["concat_label"]].iloc[data.codes >= 0].unique()
        if not panels.loc[data.ids, sources].to_numpy().all():
            raise ValueError("Choose transcripts measured in all selected groups.")
    if replicate is None and unit == "Counts":
        return np.arange(len(data.groups)), data.pooled
    meta, counts, operator = _aggregate.aggregate(
        adata, data.values, data.codes, len(data.groups), replicate, []
    )
    labels, values = meta["group"].to_numpy(), _dense(counts)
    if unit == "Counts":
        return labels, values
    if not isinstance(library_key, str) or library_key in (groupby, replicate):
        raise ValueError("CPM requires library_key naming full-library count totals in obs.")
    library = data.library_size(adata.layers[layer], obs=adata.obs, library_key=library_key)
    depth = operator @ library
    if (depth <= 0).any():
        raise ValueError("CPM is undefined for a pseudobulk with zero library counts.")
    cpm = 1e6 * values / depth[:, None]
    return labels, cpm if unit == "CPM" else np.log2(1 + cpm)


def isoform_expression(
    adata,
    gene,
    groupby,
    *,
    transcripts=None,
    top_n=2,
    replicate=None,
    unit="Counts",
    library_key=None,
    groups=None,
    layer="counts",
    transcript_data=None,
    highlight=False,
    intron_scale="auto",
    label_event=None,
    figsize=None,
) -> Figure:
    """Plot pooled transcript counts or expression with equal weight per replicate.

    Set replicate to an obs column for one point per observed group–replicate
    pair and bars at their arithmetic mean. Counts are summed before any
    transformation. For unit="CPM" or "log2(CPM + 1)", supply library_key
    naming full-library count totals in obs, even for a filtered matrix.
    Normalisation and any log transform precede averaging over replicates.
    """
    _aggregate.design(adata, groupby, replicate, None)
    data = usage(
        adata, gene, groupby, top_n=top_n, transcripts=transcripts, groups=groups, layer=layer
    )
    labels, values = _expression_values(adata, data, groupby, replicate, unit, layer, library_key)
    return render(
        _bars,
        adata,
        data,
        gene,
        groupby,
        transcript_data,
        figsize,
        highlight=highlight,
        intron_scale=intron_scale,
        label_event=label_event,
        values=values,
        labels=labels,
        replicate=replicate,
        unit=unit,
    )


def isoform_codetection(
    adata,
    gene,
    *,
    transcripts=None,
    top_n=2,
    basis="umap",
    groupby=None,
    layer="counts",
    transcript_data=None,
    highlight=False,
    intron_scale="auto",
    size=None,
    figsize=None,
) -> Figure:
    """Map two transcripts together in individual cells or spots.

    A positive raw count indicates detection. Colour distinguishes neither,
    either or both transcripts, with incomplete panels shown separately.
    Pass two explicit IDs in upper-to-lower order or rank with top_n=2.
    Optional groupby affects ranking only. Set basis="spatial" for downward y.
    """
    _individual(adata)
    xy = coordinates(adata, basis)
    data, values = plot_values(
        adata,
        gene,
        groupby=groupby,
        metric="detection",
        transcripts=transcripts,
        top_n=top_n,
        layer=layer,
    )
    if len(data.ids) != 2:
        raise ValueError("Select exactly two different transcripts for co-detection.")
    models = models_for(adata, data, gene, transcript_data)
    size = np.clip(18000 / len(xy), 1.2, 36) if size is None else _positive(size, "size")
    code = values @ np.array([1, 2])
    code[np.isnan(code)] = 4
    labels = ["Neither", "Upper only", "Lower only", "Both", "Incomplete panel"]
    colors = [GRID, *ISOFORM_COLORS[:2], ISOFORM_COLORS[3], MUTED]
    with mpl.rc_context(STYLE):
        id_width = _span(data.ids, 9)
        if figsize is None:
            figsize = (max(8.5, (id_width + 0.65) / 0.39), 4.25)
        fig = plt.figure(figsize=figsize, layout="none")
        try:
            tracks = fig.add_axes([0.026, 0.315, 0.39, 0.47])
            draw_tracks(
                tracks,
                gene,
                data.ids,
                models,
                ISOFORM_COLORS,
                highlight,
                intron_scale,
                compact=fig.get_figwidth() * 0.39 < id_width + 0.65,
            )
        except Exception:
            plt.close(fig)
            raise
        ax = fig.add_axes([0.46, 0.08, 0.51, 0.82])
        ax.set_axis_off()
        ax.set_aspect("equal")
        ax.set_title("Transcript co-detection", fontsize=11, pad=10)
        handles = []
        for i in (0, 4, 1, 2, 3):
            mask = code == i
            if i == 4 and not mask.any():
                continue
            ax.scatter(*xy[mask].T, c=colors[i], s=size, linewidths=0, rasterized=len(xy) > 12000)
            handles.append(
                Line2D(
                    [],
                    [],
                    linestyle="none",
                    marker="o",
                    markersize=6,
                    color=colors[i],
                    label=f"{labels[i]}  {mask.sum():,}",
                )
            )
        if basis.removeprefix("X_") == "spatial":
            ax.invert_yaxis()
        fig.legend(
            handles=handles,
            loc="center",
            bbox_to_anchor=(0.22, 0.135),
            frameon=False,
            ncols=2,
            fontsize=8.5,
            handletextpad=0.25,
            columnspacing=1.1,
        )
    return fig
