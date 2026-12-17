"""Paired library depth, gene concordance and retained transcript models."""

import matplotlib as mpl
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.ticker import MaxNLocator, NullLocator
from scipy.stats import gaussian_kde

from .. import _genes, _qc, pp
from ._lengths import _median
from ._style import BLUE, GRID, GROUP_COLORS, INK, MUTED, STYLE, TEAL, clean_axis, observation_unit

_SIZE = (12.6, 7.58)
_DARK, _WARM = "#16394c", "#c55535"


def _style():
    return {
        **STYLE,
        "font.size": 10.5,
        "axes.labelsize": 10.5,
        "xtick.labelsize": 9.6,
        "ytick.labelsize": 9.6,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.grid": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    }


def _clean(ax, grid="y"):
    clean_axis(ax, grid=None)
    ax.tick_params(labelsize=9.6)
    ax.grid(axis=grid, color=GRID, lw=0.7)


def _axes(fig, x, y, w, h):
    return fig.add_axes([x / _SIZE[0], 1 - (y + h) / _SIZE[1], w / _SIZE[0], h / _SIZE[1]])


def _heading(fig, x, y, letter, title, subtitle):
    def text(dx, dy, value, size, **kwargs):
        fig.text(
            (x + dx) / _SIZE[0], 1 - (y + dy) / _SIZE[1], value, fontsize=size, va="top", **kwargs
        )

    text(0, -0.048, letter, 17, weight="bold", color=_DARK)
    text(0.305, 0, title, 12.6, weight="bold")
    if subtitle:
        text(0.305, 0.248, subtitle, 9.7, color=MUTED)


def _profiles(profiles):
    if not isinstance(profiles, pd.DataFrame):
        raise TypeError("Provide gene body coverage as a DataFrame.")
    if "position_pct" in profiles:
        profiles = profiles.set_index("position_pct")
    if not profiles.index.equals(pd.RangeIndex(101)):
        raise ValueError("Gene body positions must run from 0 to 100 in one-percent steps.")
    if profiles.empty or not profiles.columns.is_unique:
        raise ValueError("Provide one unique column per sample.")
    values = profiles.to_numpy(float)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Coverage must contain finite nonnegative values.")
    return profiles.columns, values


def _coverage(ax, names, values):
    _clean(ax)
    colors = (BLUE, TEAL, *GROUP_COLORS)
    for i, (name, v) in enumerate(zip(names, values.T, strict=True)):
        start = v[:10].mean()
        ratio = f"{v[-10:].mean() / start:.2f}" if start else "n/a"
        ax.plot(
            np.arange(101), v, color=colors[i % len(colors)], lw=2.05, label=f"{name}      {ratio}"
        )
    low, high = values.min(), values.max()
    limits = (max(0, np.floor(low * 5) / 5), high * 1.04 or 1)
    ax.set(
        xlim=(-0.5, 100.5),
        ylim=limits,
        ylabel="Relative coverage",
        xlabel="Transcript position, 5′ to 3′ (%)",
        xticks=range(0, 101, 20),
    )
    ax.yaxis.set_major_locator(MaxNLocator(5, steps=[1, 2, 5, 10]))
    ax.legend(
        loc="lower right",
        facecolor="white",
        framealpha=1,
        edgecolor="white",
        bbox_to_anchor=(0.96, 0.025),
        title="3′ / 5′ ratio",
        fontsize=10,
        title_fontsize=10,
        frameon=True,
        handlelength=2.25,
        ncols=(len(names) + 5) // 6,
    )


def gene_body_coverage(profiles, *, ax=None):
    """Plot relative coverage from 5′ to 3′ and return the Matplotlib Figure.

    Supply a DataFrame of precomputed profiles with one column per sample and
    positions 0 through 100 as the index or a position_pct column. Each ratio
    divides mean coverage at positions 91–100 by the mean at 0–9. Zero initial
    coverage gives an undefined ratio. No normalization is applied.
    """
    names, values = _profiles(profiles)
    with mpl.rc_context(_style()):
        if ax is None:
            _, ax = plt.subplots(figsize=(6.2, 3.2), layout="constrained")
        _coverage(ax, names, values)
    return ax.figure


def _paired(adata, reference, layer, genes, totals):
    """Align the same observations and require matching stable IDs and symbols."""
    if not adata.obs_names.is_unique or not reference.obs_names.is_unique:
        raise ValueError("Matching requires unique obs_names in both libraries.")
    order = reference.obs_names.get_indexer(adata.obs_names)
    if not len(order) or (order < 0).any():
        raise ValueError("Every observation in adata must have a matching reference obs_name.")
    for key in ("sample", "barcode"):
        if key in adata.obs and key in reference.obs:
            if not np.array_equal(adata.obs[key], reference.obs[key].iloc[order]):
                raise ValueError(f"Conflicting {key} for matched observations.")
    if reference.uns.get("allos", {}).get("feature_type") not in (None, "gene"):
        raise ValueError("Supply a gene-level reference.")
    counts = _genes.raw_layer(reference, layer)[order]
    depth = _genes.row_totals(counts), _genes.row_totals(_genes.count_layer(adata, layer))
    ref = reference.var.reindex(columns=["gene_symbol", "gene_id"]).copy()
    ids = "gene_id" in genes and (
        "gene_id" in reference.var or genes.gene_id.isin(reference.var_names).any()
    )
    key = "gene_id" if ids else "gene_symbol"
    if key not in reference.var:
        ref[key] = reference.var_names
    keys = [key]
    if ids and "gene_symbol" in reference.var:
        keys.append("gene_symbol")
    # Ambiguous symbols alone must never merge distinct loci.
    tables = []
    for frame, values in ((ref, np.asarray(counts.sum(axis=0)).ravel()), (genes, totals)):
        unique = frame[key].notna() & frame[key].ne("") & ~frame[key].duplicated(keep=False)
        tables.append(frame[keys].assign(counts=values).loc[unique].reset_index(drop=True))
    shared = tables[0].merge(tables[1], on=keys, validate="one_to_one")
    xy = shared[["counts_x", "counts_y"]].to_numpy(float)
    xy = xy[xy.any(axis=1)]
    if not len(xy):
        raise ValueError("No detected genes with matching keys in the two libraries.")
    return depth, np.log1p(xy).T


def _data(adata, reference, layer, min_pct_gene):
    stats = pp.filter_transcripts(
        adata, min_counts=1, min_pct_gene=min_pct_gene, layer=layer, preview=True
    )
    codes, genes = _genes.gene_map(adata)
    totals = stats.total_counts.to_numpy()
    gene_totals = _genes.pooled_gene_totals(totals, codes, len(genes))
    depth, xy = _paired(adata, reference, layer, genes, gene_totals)
    lengths, _ = _qc.annotations(adata)
    keep = stats.keep & lengths.notna()
    if not keep.any():
        raise ValueError("No detected transcript models pass the filters.")
    n = np.bincount(codes[keep])
    bars = np.histogram(n, bins=[1, 2, 4, 6, np.inf])[0]
    return depth, xy, bars, lengths[keep].to_numpy(), totals[keep], stats.keep.sum()


def _depth(fig, depth, labels):
    ax = _axes(fig, 0.69, 0.79, 2.52, 2.21)
    _clean(ax)
    values = np.log1p(depth)
    low = np.floor(values.min() * 4) / 4
    high = max(low + 1, np.ceil(values.max() * 5) / 5)
    top = round(high + 0.14 * (high - low), 2)
    for x, (raw, vals, color) in enumerate(zip(depth, values, (BLUE, TEAL), strict=True)):
        lo, q1, q2, q3, hi = np.percentile(vals, [0, 25, 50, 75, 100])
        if lo != hi:
            y = np.linspace(lo, hi, 350)
            den = gaussian_kde(vals)(y)
            r = 0.41 * den / den.max()
            ax.fill_betweenx(y, x - r, x + r, fc=color, alpha=0.84, linewidth=0, zorder=3)
        ax.plot([x, x], [lo, hi], color=_DARK, lw=0.85, zorder=4)
        ax.plot([x, x], [q1, q3], color=_DARK, lw=4.4, solid_capstyle="round", zorder=4)
        ax.scatter(x, q2, color="white", ec=_DARK, s=27, lw=1, zorder=5)
        ax.text(
            x,
            round(top - 0.048 * (top - low), 2),
            f"{np.median(raw):,.1f}".removesuffix(".0"),
            color=color,
            ha="center",
            va="center",
            weight="bold",
            size=11.5,
        )
    ax.set(xlim=(-0.55, 1.55), ylim=(low, top), ylabel="ln(1 + UMIs)")
    ax.yaxis.set_major_locator(MaxNLocator(6, steps=[1, 2, 5, 10]))
    ax.set_xticks([0, 1], labels, color=INK)
    ax.set_title("Median UMIs", fontsize=9.5, pad=2, color=MUTED)


def _concordance(fig, x, y, labels):
    rho = f"{np.corrcoef(x, y)[0, 1]:.3f}" if np.ptp(x) and np.ptp(y) else "n/a"
    n = "1 gene" if len(x) == 1 else f"{len(x):,} genes"
    _heading(fig, 3.54, 0.105, "b", "Gene count concordance", f"{n}  ·  Pearson r = {rho}")
    ax = _axes(fig, 4.27, 1.01, 2.59, 1.99)
    _clean(ax, "both")
    high = np.ceil(max(x.max(), y.max()))
    lim = (-0.42, high + 0.55)
    cmap = LinearSegmentedColormap.from_list(
        "gene density", ["#aacee0", "#347fa2", "#094165", "#032134"]
    )
    hb = ax.hexbin(
        x,
        y,
        gridsize=55,
        extent=(-0.18, high + 0.27) * 2,
        cmap=cmap,
        mincnt=1,
        linewidths=0.13,
        norm=LogNorm(vmin=1),
    )
    ax.plot([0, high + 0.3], [0, high + 0.3], ls=(0, (3, 3)), lw=1, c="#697b89", zorder=0.8)
    ax.set(
        xlim=lim,
        ylim=lim,
        xlabel=f"{labels[0]}  ·  ln(1 + UMIs)",
        ylabel=f"{labels[1]}  ·  ln(1 + UMIs)",
    )
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(MaxNLocator(5, steps=[1, 2, 3, 5, 10], integer=True))
    q = np.linspace(0, high + 0.45, 180)
    for values, bounds, color, alpha, horizontal in [
        (x, (4.27, 0.655, 2.59, 0.335), BLUE, 0.55, True),
        (y, (6.89, 1.01, 0.31, 1.99), TEAL, 0.65, False),
    ]:
        marginal = _axes(fig, *bounds)
        if np.ptp(values):
            fill = marginal.fill_between if horizontal else marginal.fill_betweenx
            fill(q, 0, gaussian_kde(values)(q), fc=color, alpha=alpha)
        marginal.set(xlim=lim if horizontal else (0, None), ylim=(0, None) if horizontal else lim)
        marginal.set_axis_off()
    key = _axes(fig, 7.42, 1.11, 0.095, 1.72)
    vmax = int(hb.get_array().max())
    if vmax == 1:
        key.set_axis_off()
        return
    cb = fig.colorbar(hb, cax=key)
    ticks = 10 ** np.arange(int(np.log10(vmax)) + 1) if vmax >= 10 else [1, vmax]
    cb.set_ticks(ticks, labels=[f"{t:,}" for t in ticks])
    cb.solids.set_rasterized(False)
    cb.minorticks_off()
    cb.outline.set_visible(False)
    key.tick_params(length=0, pad=3, labelsize=9)
    key.set_title("Genes\nper bin", fontsize=9, loc="center", pad=6)


def _isoforms(fig, bars):
    ax = _axes(fig, 8.98, 0.755, 3.45, 2.245)
    _clean(ax)
    ax.bar(range(4), bars, width=0.68, color=["#24688d", "#3286a6", "#39a399", "#79c7ac"], zorder=3)
    top = round(bars.max() / 0.805, -1 if bars.max() >= 1000 else 2)
    for i, b in enumerate(bars):
        ax.text(
            i,
            b + top / 60,
            f"{b:,}\n{b / bars.sum():.1%}",
            ha="center",
            va="bottom",
            size=9.8,
            linespacing=1.1,
        )
    ax.set(ylim=(0, top), xlabel="Retained isoforms", ylabel="Genes")
    ax.yaxis.set_major_locator(MaxNLocator(4, integer=True, steps=[1, 2, 5, 10]))
    ax.yaxis.set_major_formatter("{x:,.0f}")
    ax.set_xticks(range(4), ["1", "2–3", "4–5", "≥6"], color=INK)


def _lengths(fig, bp, counts, full):
    ax = _axes(fig, 0.69, 4.72, 11.69 if full else 5.29, 2.22)
    _clean(ax)
    low, high = bp.min(), bp.max()
    if low == high:
        low, high = low * 0.8, high * 1.2
    bins = np.geomspace(low, high, 61)
    h, _ = np.histogram(bp, bins, weights=counts)
    pct = h / h.sum() * 100
    med = _median(bp, counts)
    ax.bar(
        bins[:-1],
        pct,
        width=np.diff(bins),
        align="edge",
        color=BLUE,
        alpha=0.89,
        edgecolor="white",
        linewidth=0.32,
        zorder=2,
    )
    top = np.ceil(1.05 * pct.max() * 20) / 20
    limits = low * 0.99, high * 1.025
    powers = np.arange(np.floor(np.log10(low)), np.ceil(np.log10(high)) + 1)
    ticks = np.outer(10**powers, [1, 3]).ravel()
    ticks = ticks[(ticks >= limits[0]) & (ticks <= limits[1])]
    if len(ticks) < 2:
        ticks = np.geomspace(low, high, 4)
    ax.set_xscale("log")
    ax.set_xticks(ticks, [f"{v / 1000:.4g}" for v in ticks])
    ax.set(
        xlim=limits,
        ylim=(0, top),
        ylabel="UMIs per bin (%)",
        xlabel="Spliced transcript length (kb)",
    )
    ax.xaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_locator(MaxNLocator(6, steps=[1, 2, 5, 10]))
    line = ax.axvline(med, color=_WARM, linewidth=1.5, ls=(0, (3, 2)))
    line.set_path_effects([pe.withStroke(linewidth=2.7, foreground="white")])
    left = med > low * (high / low) ** 0.3
    label = f"{med:,.1f}".removesuffix(".0")
    ax.annotate(
        f"Weighted median\n{label} bp",
        xy=(med, round(top * 0.955, 2)),
        xytext=(-9 if left else 9, 0),
        textcoords="offset points",
        va="top",
        ha="right" if left else "left",
        color=_WARM,
        size=10,
    )


def qc_overview(
    adata,
    reference,
    *,
    gene_body=None,
    min_pct_gene=2,
    layer="counts",
    labels=("Illumina", "Nanopore"),
    title=None,
    coverage_title=None,
    figsize=_SIZE,
):
    """Compare transcript counts with a gene reference for the same observations.

    Match every obs_name in adata to reference. Both inputs use the same named
    raw count layer. Labels name the reference first and transcript data second.
    Gene totals use all assigned counts. Compare detected genes by stable ID
    and matching symbol, or by unambiguous symbol when IDs are unavailable.

    The lower histogram and isoform counts include detected, annotated models
    retaining at least min_pct_gene percent of their pooled gene counts. Lengths
    are spliced bases weighted by these counts. Optionally add precomputed
    profiles as in gene_body_coverage. title prefixes the matched observation
    count and coverage_title identifies the profile source. Return a Figure.
    """
    if (
        not isinstance(labels, (list, tuple))
        or len(labels) != 2
        or not all(isinstance(s, str) and s.strip() for s in labels)
    ):
        raise ValueError("labels must give two library names.")
    profiles = _profiles(gene_body) if gene_body is not None else None
    depth, xy, bars, bp, counts, n = _data(adata, reference, layer, min_pct_gene)
    unit = observation_unit(adata).lower()
    matched = f"{adata.n_obs:,} matched {unit if adata.n_obs > 1 else unit[:-1]}"
    models = f"{len(bp):,}" if len(bp) == n else f"{len(bp):,} / {n:,}"
    with mpl.rc_context(_style()):
        fig = plt.figure(figsize=figsize, layout="none")
        _heading(
            fig,
            0.08,
            0.105,
            "a",
            f"UMIs per {unit[:-1]}",
            f"{title}  ·  {matched}" if title else matched,
        )
        _depth(fig, depth, labels)
        _concordance(fig, *xy, labels)
        _heading(
            fig,
            8.29,
            0.105,
            "c",
            "Isoforms per gene",
            f"{bars.sum():,} genes  ·  {models} transcript models",
        )
        _isoforms(fig, bars)
        _heading(
            fig,
            0.08,
            3.91,
            "d",
            "Transcript length by UMI abundance",
            f"{len(bp):,} transcripts  ·  {counts.sum():,} assigned UMIs",
        )
        _lengths(fig, bp, counts, profiles is None)
        if profiles is not None:
            _heading(fig, 6.41, 3.91, "e", "Gene body coverage", coverage_title)
            _coverage(_axes(fig, 7.07, 4.72, 5.31, 2.22), *profiles)
    return fig
