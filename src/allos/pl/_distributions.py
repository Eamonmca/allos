"""Global count distributions and support plots before labels are available."""

from textwrap import fill

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FixedLocator, MaxNLocator, StrMethodFormatter
from scipy.stats import spearmanr

from .. import _genes, _qc, pp
from .._usage import _select
from ._style import (
    BLUE,
    EXCLUDE,
    INK,
    MUTED,
    QC_STYLE,
    TEAL,
    clean_axis,
    density_scale,
    group_colors,
    heading,
    mark_median,
    observation_unit,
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
    "n_cells_by_counts": "Supporting observations",
    "gene_counts": "Parent gene counts",
    "pct_gene_counts": "Gene share (%)",
    "mean_counts": "Mean counts",
    "transcript_length": "Spliced length (bp)",
}


def _unit(adata, axis):
    if axis not in ("obs", "var"):
        raise ValueError("axis must be 'obs' or 'var'.")
    return observation_unit(adata) if axis == "obs" else "Transcripts"


def _values(adata, layer, axis, metrics):
    mapping = OBS if axis == "obs" else VAR
    keys = _select(list(mapping), list(mapping)[:4] if metrics is None else metrics, "metrics")
    if axis == "obs":
        frame = _qc.metrics(adata, layer, observations_only=True)
    else:
        frame = _qc.feature_metrics(adata, layer, annotate="transcript_length" in keys)
        mapping = {**VAR, "n_cells_by_counts": f"Supporting {observation_unit(adata).lower()}"}
    _select(frame.columns, keys, "metrics")
    return [(mapping[k], frame[k].to_numpy(dtype=float)) for k in keys]


def _number(value):
    if value == 0 or abs(value) >= 1:
        return f"{value:,.2f}".rstrip("0").rstrip(".")
    return f"{value:.2g}"


def _ticks(axis, raw, log, percentage=False):
    """Use actual metric values on a log1p-spaced axis, even around zero."""
    lo, hi = raw.min(), raw.max()
    suffix = "%" if percentage else ""
    if log and hi > lo:
        if np.log1p(hi) - np.log1p(lo) > 2:
            steps = 10.0 ** np.arange(0, np.log10(hi) + 1)
            ticks = np.r_[0, steps] if hi > 200 else np.r_[0, 1, 3, 10, 30, 100, 200]
            ticks = ticks[(ticks >= lo) & (ticks <= hi)]
            # Keep enough labels on a short interval between two powers of ten.
            if len(ticks) < 3:
                ticks = np.sort(np.outer(steps, [1, 2, 5]).ravel())
                ticks = ticks[(ticks >= lo) & (ticks <= hi)]
                if lo == 0:
                    ticks = np.r_[0, ticks]
            if len(ticks) > 8:
                ticks = ticks[:: int(np.ceil(len(ticks) / 7))]
        else:
            ticks = MaxNLocator(nbins=4).tick_values(lo, hi)
            ticks = ticks[(ticks >= lo) & (ticks <= hi)]
        axis.set_major_locator(FixedLocator(np.log1p(ticks)))
    elif hi == lo:
        axis.set_major_locator(FixedLocator([np.log1p(lo) if log else lo]))
    else:
        axis.set_major_locator(MaxNLocator(nbins=5, integer=(raw == np.floor(raw)).all()))

    def label(x, _):
        value = np.expm1(x) if log else x
        if hi >= 1e6 and abs(value) >= 1e6 - 0.01:
            return f"{value / 1e6:,.4g}M"
        return _number(value) + suffix

    axis.set_major_formatter(label)


def _bins(values):
    # Centre narrow integer data on discrete ticks, including true zero counts.
    lo, hi = values.min(), values.max()
    if hi < 2**50 and hi - lo < 40 and (values == np.floor(values)).all():
        return np.arange(lo - 0.5, hi + 1.5)
    return min(45, max(8, int(np.sqrt(len(values)))))


def _violin(ax, raw, names, codes, colors, log, percentage):
    from seaborn import violinplot

    ticks, samples, positions = [], [], []
    for i, name in enumerate(names):
        a = raw[(codes == i) & np.isfinite(raw)]
        ticks.append(f"{fill(str(name), 12, break_on_hyphens=False)}\nn = {len(a):,}")
        if not len(a):
            ax.text(i, 0.5, "NA", transform=ax.get_xaxis_transform(), ha="center", color=MUTED)
            continue
        if np.ptp(a):
            # Bound KDE work per group. All observations still enter the quartiles.
            sample = a if len(a) <= 10000 else np.quantile(a, np.linspace(0, 1, 10000))
            samples.append(np.log1p(sample) if log else sample)
            positions.append(np.full(len(sample), i))
        q = np.percentile(a, [25, 50, 75])
        lo, med, hi = np.log1p(q) if log else q
        ax.plot([i, i], [lo, hi], lw=3, color=INK, zorder=4)
        ax.plot(i, med, "o", ms=5, mfc="white", mec=INK, zorder=5)
        ax.text(
            i,
            1.02,
            _number(q[1]) + ("%" if percentage else ""),
            transform=ax.get_xaxis_transform(),
            ha="center",
            color=INK,
            fontsize=8.5,
        )
    if samples:
        x = np.concatenate(positions)
        violinplot(
            x=x,
            y=np.concatenate(samples),
            hue=x,
            palette=dict(enumerate(colors)),
            order=range(len(names)),
            cut=0,
            density_norm="width",
            inner=None,
            width=0.76,
            linewidth=0.7,
            linecolor=INK,
            saturation=0.85,
            alpha=0.83,
            legend=False,
            dodge=False,
            ax=ax,
        )
    ax.set_xticks(range(len(names)), ticks)
    ax.set_xlim(-0.55, len(names) - 0.45)


def distributions(adata, groupby, groups, layer, figsize, *, metrics, kind, axis, log):
    if groupby is not None and (axis != "obs" or kind != "violin"):
        raise ValueError("Grouped distributions require axis='obs' and kind='violin'.")
    if kind not in ("hist", "violin"):
        raise ValueError("kind must be 'hist', 'violin' or 'summary'.")
    unit = _unit(adata, axis)
    labels, codes = _qc.group_index(adata, groupby, groups)
    panels = _values(adata, layer, axis, metrics)
    colors = group_colors(adata, groupby, labels)
    if axis == "var":
        codes = np.zeros(adata.n_vars, dtype=int)
    cols = 3 if len(panels) in (3, 6) else min(2, len(panels))
    rows = (len(panels) + cols - 1) // cols
    width = max(4.5 if cols != 3 else 3.97, 0.97 * len(labels) + 0.65)
    violin = kind == "violin"
    with mpl.rc_context(QC_STYLE):
        fig, axes = plt.subplots(
            rows,
            cols,
            figsize=figsize or (width * cols, (2.96 if violin else 2.5) * rows),
            squeeze=False,
            layout="constrained",
        )
        for ax, (title, raw) in zip(axes.flat, panels, strict=False):
            clean_axis(ax)
            values = raw[np.isfinite(raw) & (codes >= 0)]
            pct = "%" in title
            if not values.size:
                heading(ax, title)
                ax.text(
                    0.5, 0.5, "No defined values", transform=ax.transAxes, ha="center", color=MUTED
                )
                ax.set(xticks=[], yticks=[])
                continue
            if violin:
                ax.set_title(title, loc="left", pad=23)
                ax.set_title(
                    "Median", loc="right", pad=23, fontsize=8.5, fontweight="normal", color=MUTED
                )
                _violin(ax, raw, labels, codes, colors, log, pct)
                scale = ax.yaxis
            else:
                scaled = np.log1p(values) if log else values
                median = np.median(values)
                heading(ax, title, "Median  " + _number(median) + ("%" if pct else ""))
                ax.hist(scaled, bins=_bins(scaled), color=BLUE, edgecolor="white", linewidth=0.55)
                mark_median(ax, np.log1p(median) if log else median)
                ax.set_ylabel(f"{unit}  (n = {values.size:,})")
                ax.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
                ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
                ax.margins(x=0.015, y=0.08)
                scale = ax.xaxis
            _ticks(scale, values, log, pct)
        if log:
            fig.supxlabel("Log1p spacing   ·   original units", fontsize=8, color=MUTED)
        for ax in list(axes.flat)[len(panels) :]:
            ax.remove()
    return fig


def scatter(adata, x, y, *, axis, layer, log, figsize, min_counts, min_transcripts):
    unit = _unit(adata, axis)
    if x is None:
        x = "total_counts"
    if y is None:
        y = "n_transcripts_by_counts" if axis == "obs" else "n_cells_by_counts"
    preview = min_counts is not None or min_transcripts is not None
    if preview:
        if (axis, x, y) != ("obs", "total_counts", "n_transcripts_by_counts"):
            raise ValueError("Filter previews require the default count and transcript axes.")
        table = pp.filter_cells(
            adata, min_counts=min_counts, min_transcripts=min_transcripts, layer=layer, preview=True
        )
        xlabel, ylabel = OBS[x], OBS[y]
        xs, ys = table[[x, y]].to_numpy(dtype=float).T
    else:
        (xlabel, xs), (ylabel, ys) = _values(adata, layer, axis, [x, y])
    valid = np.isfinite(xs) & np.isfinite(ys)
    if not valid.any():
        raise ValueError("No observations or transcripts have both requested metrics.")
    xs, ys = xs[valid], ys[valid]
    rho = f"{spearmanr(xs, ys).statistic:.2f}" if np.ptp(xs) and np.ptp(ys) else "NA"
    with mpl.rc_context(QC_STYLE):
        fig = plt.figure(figsize=figsize or (6.6, 4.85), layout="constrained")
        fig.get_layout_engine().set(w_pad=0.055, h_pad=0.055, wspace=0.025, hspace=0.025)
        grid = fig.add_gridspec(2, 2, height_ratios=(1, 5), width_ratios=(5, 1))
        ax = fig.add_subplot(grid[1, 0])
        top = fig.add_subplot(grid[0, 0], sharex=ax)
        side = fig.add_subplot(grid[1, 1], sharey=ax)
        clean_axis(ax, grid="both")
        u, v = (np.log1p(xs), np.log1p(ys)) if log else (xs, ys)
        mesh = scatter_density(ax, u, v)
        suffix = "  ·  log1p" if log else ""
        ax.set(xlabel=xlabel + suffix, ylabel=ylabel + suffix)
        for scale, values, label in ((ax.xaxis, xs, xlabel), (ax.yaxis, ys, ylabel)):
            _ticks(scale, values, log, "%" in label)
        for panel, vals, orientation in ((top, u, "vertical"), (side, v, "horizontal")):
            panel.hist(
                vals,
                bins=_bins(vals),
                orientation=orientation,
                color="#8fbfcf",
                edgecolor="white",
                linewidth=0.45,
            )
            panel.set_axis_off()
        n_label = f"{valid.sum():,}" if valid.all() else f"{valid.sum():,} of {len(valid):,}"
        heading(top, f"{n_label} {unit.lower()}", f"Spearman ρ = {rho}")
        if preview:
            # Freeze the data limits before shading so the mask cannot expand them.
            ax.set_xlim(ax.get_xlim())
            ax.set_ylim(ax.get_ylim())
            limits = []
            for limit, name, draw, shade, bounds in (
                (min_counts, "counts", ax.axvline, ax.axvspan, ax.get_xlim()),
                (min_transcripts, "transcripts", ax.axhline, ax.axhspan, ax.get_ylim()),
            ):
                if limit is None:
                    continue
                limits.append(f"≥ {limit:,} {name}")
                pos = np.log1p(limit) if log else limit
                if pos > bounds[0]:
                    shade(bounds[0], min(bounds[1], pos), color=EXCLUDE, alpha=0.10, lw=0, zorder=0)
                if bounds[0] <= pos <= bounds[1]:
                    draw(pos, ls="--", color=EXCLUDE, lw=1.1)
            n = int(table.keep.sum())
            fig.supxlabel(
                "   ·   ".join(
                    limits + [f"{n:,} of {len(table):,} retained  ({100 * n / len(table):.1f}%)"]
                ),
                fontsize=9,
                color=INK,
            )
        if mesh is not None:
            density_scale(fig, [side, top, ax], [mesh], unit)
    return fig


def rank(adata, *, axis, min_counts, layer, figsize):
    unit = _unit(adata, axis)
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
    with mpl.rc_context(QC_STYLE):
        fig, (a, b) = plt.subplots(1, 2, figsize=figsize or (9, 3.3), layout="constrained")
        for ax in (a, b):
            clean_axis(ax)
            ax.set(xlabel=f"{unit} ranked by counts", xlim=(0, len(totals)))
            ax.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
            ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        x = np.r_[0, ranks]
        depth = np.r_[totals[0], totals]
        a.step(x, depth, where="pre", color=BLUE, lw=1.6)
        a.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
        a.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        a.set_ylabel("Assigned counts")
        a.set_ylim(bottom=0, top=max(1, totals[0] * 1.05))
        b.set(ylim=(0, 103), ylabel="Cumulative share of counts")
        b.set_yticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
        if total:
            share = np.r_[0, cumulative * 100.0 / total]
            b.plot(x, share, color=TEAL, lw=1.8)
        else:
            b.text(0.5, 0.5, "No assigned counts", transform=b.transAxes, ha="center", color=MUTED)
        n = len(ranks) if min_counts is None else int(np.count_nonzero(totals >= min_counts))
        a.fill_between(x[: n + 1], depth[: n + 1], step="pre", color=BLUE, alpha=0.1, lw=0)
        if total:
            b.fill_between(x[: n + 1], share[: n + 1], color=TEAL, alpha=0.09, lw=0)
        if min_counts is not None:
            kept = cumulative[n - 1] if n else 0
            pct = f"{100 * int(kept) / total:.1f}%" if total else "NA"
            heading(
                a,
                f"≥ {min_counts:,} counts",
                f"{n:,} of {len(ranks):,} kept  ({100 * n / len(ranks):.1f}%)",
            )
            heading(b, "Counts retained", f"{kept:,}  ({pct})")
            for ax in (a, b):
                ax.axvspan(n, len(ranks), color=EXCLUDE, alpha=0.09, lw=0)
                ax.axvline(n, ls="--", color=EXCLUDE, lw=1.1, clip_on=False)
            if n:
                a.plot(n, totals[n - 1], "o", mfc="white", mec=BLUE, clip_on=False)
                if total:
                    b.plot(n, share[n], "o", mfc="white", mec=TEAL, clip_on=False)
        else:
            heading(a, "Count distribution", f"{len(ranks):,} {unit.lower()}")
            heading(b, "Cumulative counts", f"{total:,} assigned")
    return fig
