"""Between-library QC, with no assumption of matched cells."""

from textwrap import fill

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

from .._comparison import compare_gene_counts, compare_qc
from ._style import (
    BLUE,
    EXCLUDE,
    GRID,
    INK,
    MUTED,
    QC_STYLE,
    TEAL,
    clean_axis,
    density_scale,
    heading,
    observation_unit,
    scatter_density,
)


def libraries(datasets, *, groupby=None, layer, min_counts, min_transcripts, figsize):
    """Show exact medians, quartiles and retention on one scale per column."""
    frame = compare_qc(
        datasets,
        groupby=groupby,
        layer=layer,
        min_counts=min_counts,
        min_transcripts=min_transcripts,
    )
    units = (
        {observation_unit(data) for data in datasets.values()}
        if groupby is None
        else {observation_unit(datasets)}
    )
    unit = units.pop() if len(units) == 1 else "Observations"
    labels = [fill(str(k), 20, break_on_hyphens=False) for k in frame.index]
    cols = {
        "median_counts": "Counts",
        "median_transcripts": "Transcripts",
        "median_genes": "Genes",
        "median_multi_isoform_genes": "Genes ≥2 isoforms",
    }
    limits = [
        f"≥{value:,} {name}"
        for name, value in (("counts", min_counts), ("transcripts", min_transcripts))
        if value is not None
    ]
    if limits:
        cols.update(pct_obs_kept=unit, pct_counts_kept="Counts")
    label_width = max(1.05, 0.087 * max(len(s) for k in labels for s in k.splitlines()) + 0.25)
    varied = frame.n_vars.nunique() > 1
    count_width = 1.94 if varied else 1.05
    row_height = 0.51 + 0.16 * max(s.count("\n") for s in labels)
    width = label_width + count_width + len(cols) * 1.34
    n = len(labels)
    with mpl.rc_context(QC_STYLE):
        fig, ax = plt.subplots(figsize=figsize or (width, 1.14 + row_height * n), layout="none")
        fig.subplots_adjust(left=0.018, right=0.982, bottom=0.035, top=0.96)
        ax.set_axis_off()
        ax.set(xlim=(0, width), ylim=(n - 0.45, -0.5 - 0.99 / row_height))
        start = label_width + count_width
        sections = [
            (0, start - 0.20, "Input", INK),
            (start, start + 4 * 1.34 - 0.20, f"Median per {unit[:-1].lower()}", BLUE),
        ]
        if limits:
            sections.append((start + 4 * 1.34, width, "Retained", TEAL))
        for left, right, title, color in sections:
            ax.text(left, -0.5 - 0.73 / row_height, title, color=color, fontsize=10, weight="bold")
            ax.hlines(-0.5 - 0.54 / row_height, left, right, color=color, lw=1.1)
        if limits:
            ax.text(
                width,
                -0.5 - 0.73 / row_height,
                "\n".join(limits),
                va="center",
                ha="right",
                color=MUTED,
                fontsize=7.6,
            )

        legend_x = start + 2.95
        legend_y = -0.5 - 0.78 / row_height
        ax.hlines(legend_y, legend_x, legend_x + 0.36, color=BLUE, lw=3)
        ax.plot(legend_x + 0.18, legend_y, "o", ms=5, color=INK, mec="white", mew=0.6)
        ax.text(
            legend_x + 0.44, legend_y, "Median and middle 50%", va="center", color=MUTED, fontsize=8
        )

        def header(x, text):
            ax.text(x, -0.5 - 0.18 / row_height, text, fontsize=8.5, color=MUTED)

        header(0, "Dataset")
        header(label_width, unit)
        if varied:
            header(label_width + 0.88, "Panel IDs")
        for i, label in enumerate(labels):
            ax.hlines(i - 0.5, 0, width, lw=0.6, color=GRID)
            ax.text(0, i, label, fontsize=9, weight="bold", va="center")
            ax.text(label_width, i, f"{frame.n_obs.iloc[i]:,}", va="center")
            if varied:
                ax.text(label_width + 0.88, i, f"{frame.n_vars.iloc[i]:,}", va="center")
        for j, (key, title) in enumerate(cols.items()):
            x = start + 1.34 * j
            header(x, title)
            pct = key.startswith("pct")
            values = frame[key]
            if not pct:
                metric = key.removeprefix("median_")
                q1, q3 = frame[f"q25_{metric}"], frame[f"q75_{metric}"]
                scale = 1.1 / max(1, q3.max())
            for i, value in enumerate(values):
                text = f"{value:.1f}%" if pct else f"{value:,.1f}".removesuffix(".0")
                if not np.isfinite(value):
                    text = "NA"
                else:
                    y = i + 0.125 / row_height
                    ax.hlines(y, x, x + 1.1, color=GRID, lw=3)
                    if pct:
                        ax.hlines(y, x, x + 1.1 * value / 100, color=TEAL, lw=3)
                    else:
                        ax.hlines(
                            y, x + q1.iloc[i] * scale, x + q3.iloc[i] * scale, color=BLUE, lw=3
                        )
                        ax.plot(
                            x + value * scale,
                            y,
                            "o",
                            ms=5,
                            color=INK,
                            mec="white",
                            mew=0.6,
                            zorder=3,
                        )
                ax.text(x, i - 0.04 / row_height, text, va="center")
    return fig


def render(
    adata,
    other,
    *,
    labels=("A", "B"),
    layer="counts",
    other_layer="counts",
    scale="counts",
    figsize=None,
):
    """Show positive-in-either genes only. Both panels use the same set."""
    if (
        not isinstance(labels, (tuple, list))
        or len(labels) != 2
        or not all(isinstance(s, str) and s.strip() for s in labels)
        or labels[0].strip() == labels[1].strip()
    ):
        raise ValueError("Provide two distinct, nonempty labels.")
    frame = compare_gene_counts(adata, other, layer=layer, other_layer=other_layer, scale=scale)
    nz = frame.loc[frame["log_mean"] > 0]
    x, y = np.log1p(nz[[f"{scale}_a", f"{scale}_b"]].to_numpy().T)
    mean, diff = nz[["log_mean", "log_difference"]].to_numpy().T
    r = "NA"
    if len(x) and np.ptp(x) and np.ptp(y):
        r = f"{np.corrcoef(x, y)[0, 1]:.3f}"

    with mpl.rc_context(QC_STYLE):
        fig, (left, right) = plt.subplots(
            1, 2, figsize=figsize or (9.55, 4.65), layout="constrained"
        )
        top = max(x.max(initial=0), y.max(initial=0)) or 1
        left.plot([0, top], [0, top], ls="--", color=MUTED, lw=1, zorder=1.5)
        limits = (-0.035 * top, 1.04 * top)
        left.set(xlim=limits, ylim=limits)
        for scale_axis in (left.xaxis, left.yaxis):
            scale_axis.set_major_locator(MaxNLocator(nbins=5))
        heading(left, f"Pearson r = {r}", f"{len(nz):,} of {len(frame):,} shared genes")
        unit = "ln(1 + CPM)" if scale == "cpm" else "ln(1 + counts)"
        a, b = (fill(s, 24) for s in labels)
        separator = "  ·  " if sum(map(len, labels)) <= 16 else "\n"
        left.set(xlabel=f"{a}{separator}{unit}", ylabel=f"{b}{separator}{unit}")
        right.set(xlabel=f"Mean {unit}", ylabel=f"{b} − {a}{separator}{unit}")
        if len(diff):
            bias = diff.mean()
            right.axhline(bias, lw=1.3, color=INK)
            # Mark equality separately from the sample mean.
            right.axhspan(0, 0, facecolor="none", edgecolor=MUTED, lw=1, linestyle=":", zorder=1.5)
            stat = None
            if len(diff) > 1:
                margin = 1.96 * diff.std(ddof=1)
                stat = f"±1.96 SD  [{bias - margin:+.2f}, {bias + margin:+.2f}]"
                if margin:
                    for limit in (bias - margin, bias + margin):
                        right.axhline(limit, lw=1.0, ls="--", color=EXCLUDE)
            heading(right, f"Mean Δ  {bias:+.2f}", stat)
        else:
            heading(right, "No detected genes")
        meshes = []
        for ax, u, v in ((left, x, y), (right, mean, diff)):
            ax.set_box_aspect(1)
            clean_axis(ax, grid="both")
            mesh = scatter_density(ax, u, v)
            if mesh is not None:
                meshes.append(mesh)
        if meshes:
            density_scale(fig, [left, right], meshes, "Genes")
    return fig
