"""Global count distributions and support plots before labels are available."""

from textwrap import fill

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator, StrMethodFormatter
from scipy.stats import spearmanr

from .. import _genes, _qc
from .._usage import _select
from ._style import (
    INK,
    ISOFORM_COLORS,
    MUTED,
    STYLE,
    clean_axis,
    density_scale,
    group_colors,
    scatter_density,
)

OBS = {
    "total_counts": "Assigned counts",
    "n_transcripts_by_counts": "Transcripts",
    "n_genes_by_counts": "Genes",
    "n_genes_multi_isoform": "Multi-isoform genes",
    "unassigned_counts": "Unassigned counts",
    "pct_counts_assigned": "Assigned (%)",
}
VAR = {
    "total_counts": "Transcript counts",
    "n_cells_by_counts": "Cells / spots detected",
    "gene_counts": "Parent gene counts",
    "pct_gene_counts": "Gene share (%)",
    "mean_counts": "Mean counts",
    "transcript_length": "Spliced length (bp)",
}
BLUE, GOLD, GREEN = ISOFORM_COLORS[:3]


def _unit(axis):
    if axis not in ("obs", "var"):
        raise ValueError("axis must be 'obs' or 'var'.")
    return "Cells / spots" if axis == "obs" else "Transcripts"


def _values(adata, layer, axis, metrics):
    _unit(axis)
    mapping = OBS if axis == "obs" else VAR
    keys = _select(list(mapping), list(mapping)[:4] if metrics is None else metrics, "metrics")
    if axis == "obs":
        frame = _qc.metrics(adata, layer, observations_only=True)
    else:
        frame = _qc.feature_metrics(adata, layer, annotate="transcript_length" in keys)
    _select(frame.columns, keys, "metrics")
    return [(mapping[k], frame[k].to_numpy(dtype=float)) for k in keys]


def _scaled(values, label, log):
    if log:
        return np.log1p(values), f"log(1 + {label.lower()})"
    return values, label


def _bins(values):
    # Centre narrow integer data on discrete ticks, including true zero counts.
    lo, hi = values.min(), values.max()
    if hi < 2**50 and hi - lo < 40 and (values == np.floor(values)).all():
        return np.arange(lo - 0.5, hi + 1.5)
    return min(45, max(8, int(np.sqrt(len(values)))))


def _violin(ax, raw, names, codes, colors, log):
    for i, color in enumerate(colors):
        a = raw[(codes == i) & np.isfinite(raw)]
        if not len(a):
            ax.text(i, 0.5, "NA", transform=ax.get_xaxis_transform(), ha="center", color=MUTED)
            continue
        a = np.log1p(a) if log else a
        if np.ptp(a):
            # Bound density estimation for large libraries. Quantile marks use every value.
            density = a if len(a) <= 10000 else np.quantile(a, np.linspace(0, 1, 10000))
            body = ax.violinplot(density, positions=[i], widths=0.76, showextrema=False)["bodies"][
                0
            ]
            body.set(facecolor=color, edgecolor=color, alpha=0.8, linewidth=0.7)
        lo, med, hi = np.percentile(a, [25, 50, 75])
        ax.plot([i, i], [lo, hi], lw=3, color=INK)
        ax.plot(i, med, "o", ms=5, mfc="white", mec=INK)
    ax.set_xticks(range(len(names)), [fill(str(t), 12, break_on_hyphens=False) for t in names])
    ax.set_xlim(-0.55, len(names) - 0.45)


def distributions(adata, groupby, groups, layer, figsize, *, metrics, kind, axis, log):
    if groupby is not None and (axis != "obs" or kind != "violin"):
        raise ValueError("Grouped distributions require axis='obs' and kind='violin'.")
    if kind not in ("hist", "violin"):
        raise ValueError("kind must be 'hist', 'violin' or 'summary'.")
    labels, codes = _qc.group_index(adata, groupby, groups)
    panels = _values(adata, layer, axis, metrics)
    colors = group_colors(adata, groupby, labels)
    if axis == "var":
        codes = np.zeros(adata.n_vars, dtype=int)
    cols = 3 if len(panels) in (3, 6) else min(2, len(panels))
    rows = (len(panels) + cols - 1) // cols
    width = max(4.3 if log or cols != 3 else 3.75, 0.92 * len(labels) + 0.65)
    with mpl.rc_context(STYLE):
        fig, axes = plt.subplots(
            rows,
            cols,
            figsize=figsize or (width * cols, 2.45 * rows),
            squeeze=False,
            layout="constrained",
        )
        fig.get_layout_engine().set(w_pad=0.12, h_pad=0.11, wspace=0.06, hspace=0.08)
        for ax, (title, raw) in zip(axes.flat, panels, strict=False):
            clean_axis(ax)
            values = raw[np.isfinite(raw)]
            scaled = np.log1p(values) if log else values
            label = f"{title} · log1p" if log else title
            ax.set_title(label, fontsize=10, pad=10, loc="left")
            if kind == "violin":
                _violin(ax, raw, labels, codes, colors, log)
            elif values.size:
                ax.hist(scaled, bins=_bins(scaled), color=BLUE, edgecolor="white", linewidth=0.5)
                median = np.median(values)
                ax.axvline(
                    np.log1p(median) if log else median, color=ISOFORM_COLORS[5], lw=1.3, ls="--"
                )
                ax.set_title(
                    f"Median {median:,.4g}" if not log else f"Raw median {median:,.4g}",
                    loc="right",
                    fontsize=8.5,
                    color=MUTED,
                    pad=10,
                )
                ax.set_ylabel(_unit(axis))
                ax.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
                ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
                ax.xaxis.set_major_locator(
                    MaxNLocator(nbins=5, integer=not log and (values == np.floor(values)).all())
                )
                if not log and values.max() >= 1000:
                    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
            else:
                ax.text(
                    0.5, 0.5, "No defined values", transform=ax.transAxes, ha="center", color=MUTED
                )
                ax.set(xticks=[], yticks=[])
        for ax in list(axes.flat)[len(panels) :]:
            ax.remove()
    return fig


def scatter(adata, x, y, *, axis, layer, log, figsize):
    unit = _unit(axis)
    if x is None:
        x = "total_counts"
    if y is None:
        y = "n_transcripts_by_counts" if axis == "obs" else "n_cells_by_counts"
    (xlabel, xs), (ylabel, ys) = _values(adata, layer, axis, [x, y])
    valid = np.isfinite(xs) & np.isfinite(ys)
    if not valid.any():
        raise ValueError("No observations or transcripts have both requested metrics.")
    xs, xlabel = _scaled(xs[valid], xlabel, log)
    ys, ylabel = _scaled(ys[valid], ylabel, log)
    rho = f"{spearmanr(xs, ys).statistic:.2f}" if np.ptp(xs) and np.ptp(ys) else "NA"
    with mpl.rc_context(STYLE):
        fig = plt.figure(figsize=figsize or (6.2, 4.65), layout="constrained")
        grid = fig.add_gridspec(2, 2, height_ratios=(1, 5), width_ratios=(5, 1))
        ax = fig.add_subplot(grid[1, 0])
        top = fig.add_subplot(grid[0, 0], sharex=ax)
        side = fig.add_subplot(grid[1, 1], sharey=ax)
        clean_axis(ax, grid="both")
        mesh = scatter_density(ax, xs, ys)
        ax.set(xlabel=xlabel, ylabel=ylabel)
        for scale, values in ((ax.xaxis, xs), (ax.yaxis, ys)):
            if not log and (values == np.floor(values)).all():
                scale.set_major_locator(MaxNLocator(nbins=5, integer=True))
                scale.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        for panel, vals, orientation in ((top, xs, "vertical"), (side, ys, "horizontal")):
            panel.hist(
                vals,
                bins=_bins(vals),
                orientation=orientation,
                color="#8cc6df",
                edgecolor="white",
                linewidth=0.45,
            )
            panel.set_axis_off()
        top.set_title(
            f"{valid.sum():,} of {len(valid):,} {unit.lower()}    ·    Spearman ρ = {rho}",
            loc="left",
            fontsize=9,
            pad=8,
        )
        if mesh is not None:
            density_scale(fig, [side, top, ax], [mesh], unit)
    return fig


def rank(adata, *, axis, min_counts, layer, figsize):
    unit = _unit(axis)
    if min_counts is not None:
        _qc._check_min_counts(min_counts)
    counts = _genes.count_layer(adata, layer)
    totals = _genes.row_totals(counts) if axis == "obs" else _qc._totals(counts)
    if not len(totals):
        raise ValueError("No entries to rank.")
    totals.sort()
    totals = totals[::-1]
    ranks = np.arange(1, len(totals) + 1)
    cumulative = np.cumsum(totals)
    total = cumulative[-1]
    with mpl.rc_context(STYLE):
        fig, (a, b) = plt.subplots(1, 2, figsize=figsize or (8.6, 3.1), layout="constrained")
        for ax in (a, b):
            clean_axis(ax)
            ax.set(xlabel=f"{unit} ranked by counts", xlim=(0, len(totals)))
            ax.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
            ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        a.step(np.r_[0, ranks], np.r_[totals[0], totals], where="pre", color=BLUE, lw=1.6)
        a.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
        a.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        a.set_ylabel("Assigned counts")
        a.set_ylim(bottom=0, top=max(1, totals[0] * 1.05))
        b.set(ylim=(0, 103), ylabel="Cumulative share of counts")
        b.set_yticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
        if total:
            b.plot(np.r_[0, ranks], np.r_[0, cumulative * 100.0 / total], color=GREEN, lw=1.8)
        else:
            b.text(0.5, 0.5, "No assigned counts", transform=b.transAxes, ha="center", color=MUTED)
        if min_counts is not None:
            n = int(np.count_nonzero(totals >= min_counts))
            kept = cumulative[n - 1] if n else 0
            share = f"{100 * int(kept) / total:.1f}%" if total else "NA"
            a.set_title(
                f"≥ {min_counts:,} counts    ·    {n:,} of {len(ranks):,} retained",
                loc="left",
                fontsize=9,
                pad=9,
            )
            b.set_title(f"{kept:,} counts retained    ·    {share}", loc="left", fontsize=9, pad=9)
            for ax in (a, b):
                ax.axvline(n, ls="--", color=ISOFORM_COLORS[5], lw=1.1)
            if n:
                a.plot(n, totals[n - 1], "o", mfc="white", mec=BLUE, clip_on=False)
                if total:
                    b.plot(n, 100.0 * kept / total, "o", mfc="white", mec=GREEN, clip_on=False)
    return fig
