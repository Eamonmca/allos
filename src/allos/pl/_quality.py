"""Aligned summaries of cell, spot and detected-transcript quality metrics."""

from textwrap import fill

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator, StrMethodFormatter

from .. import _qc
from .._usage import _select
from ..io._core import _membership
from ._distributions import OBS as METRICS
from ._style import (
    BLUE,
    INK,
    MUTED,
    OTHER,
    QC_STYLE,
    TEAL,
    clean_axis,
    contrast,
    group_colors,
    heading,
    observation_unit,
)


def _quantiles(values):
    values = values[np.isfinite(values)]
    return np.percentile(values, [5, 25, 50, 75, 95]) if values.size else np.full(5, np.nan)


def _summaries(adata, layer, groupby, groups, metrics):
    labels, codes = _qc.group_index(adata, groupby, groups)
    obs = _qc.metrics(adata, layer, observations_only=True)
    keys = _select(obs.columns, list(METRICS)[:4] if metrics is None else metrics, "metrics")
    bins = _membership(codes, len(labels)).T.tocsr()
    panels = {METRICS[key]: [] for key in keys}
    for start, end in zip(bins.indptr[:-1], bins.indptr[1:], strict=True):
        rows = bins.indices[start:end]
        for key in keys:
            panels[METRICS[key]].append(_quantiles(obs[key].to_numpy()[rows]))
    return labels, [f"{n:,}" for n in np.diff(bins.indptr)], panels


def _composition(kind, matrix, biotypes=None):
    """Count features per category directly from sparse positive entries."""
    if kind == "isoforms":
        names = ["1", "2–3", "4–5", "≥6"]
        bins = np.searchsorted([1, 3, 5], matrix.data)
        colors = ["#afcfdc", "#639db7", BLUE, "#123e61"]
    else:
        # Rank named types over observed transcript–group pairs, not molecules.
        detected = np.bincount(matrix.indices, minlength=matrix.shape[1])
        keys, idx = np.unique(biotypes.to_numpy(), return_inverse=True)
        freq = np.bincount(idx, weights=detected, minlength=len(keys))
        order = np.argsort(-freq, kind="stable")
        special = {"Unknown": "#85949f", "No model": OTHER}
        ranked = [keys[i] for i in order if freq[i] and keys[i] not in special]
        names = ranked[:5]
        if len(ranked) > 5:
            names.append("Other")
        names.extend(k for k in special if k in keys[freq > 0])
        palette = (BLUE, TEAL, "#7268ae", "#ce8c37", "#a75278", "#679da4")
        colors = [special.get(k, palette[i % len(palette)]) for i, k in enumerate(names)]
        lookup = {name: i for i, name in enumerate(names)}
        mapping = np.array([lookup.get(t, 5) for t in keys], dtype=np.intp)
        bins = mapping[idx[matrix.indices]]
        names = [fill(name.replace("_", " "), 26) for name in names]
    rows = np.repeat(np.arange(matrix.shape[0]), np.diff(matrix.indptr))
    counts = np.zeros((matrix.shape[0], len(names)), dtype=np.int64)
    np.add.at(counts, (rows, bins), 1)
    return names, colors, counts


def _intervals(ax, title, summaries, colors):
    upper = 0
    for i, (values, color) in enumerate(zip(summaries, colors, strict=True)):
        lo, q1, median, q3, hi = values
        if not np.isfinite(median):
            ax.text(
                0.5,
                i,
                "NA",
                transform=ax.get_yaxis_transform(),
                ha="center",
                va="center",
                color=MUTED,
            )
            continue
        upper = max(upper, hi)
        ax.plot([lo, hi], [i, i], lw=1.5, color=color)
        ax.plot([q1, q3], [i, i], lw=8, solid_capstyle="butt", color=color)
        ax.plot(median, i, "o", ms=5, mfc="white", mec=INK, mew=1)
    maximum = 100 if title == "Assigned (%)" else upper or 1
    ax.set_xlim(-0.035 * maximum, maximum * 1.04)
    ax.xaxis.set_major_locator(
        MaxNLocator(nbins=3, integer=title != "Spliced length (kb)", min_n_ticks=1)
    )
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.3g}" if maximum < 10 else "{x:,.0f}"))
    if title == "Assigned (%)":
        ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_title(title, fontsize=9, loc="left", pad=10)
    ax.grid(axis="x", color="#e2e8ec", linewidth=0.65)


def _bars(ax, title, names, colors, counts):
    ax.set_title(title, fontsize=9, loc="left", pad=10)
    totals = counts.sum(axis=1)
    left = np.zeros(len(totals))
    for name, color, values in zip(names, colors, counts.T, strict=True):
        widths = 100 * values / np.maximum(totals, 1)
        ax.barh(np.arange(len(totals)), widths, height=0.64, left=left, color=color, label=name)
        for i in np.flatnonzero(widths * ax.bbox.width / ax.figure.dpi > 40):
            ax.text(
                left[i] + widths[i] / 2,
                i,
                f"{widths[i]:.1f}%",
                color=contrast(mpl.colors.to_rgb(color)),
                fontsize=8,
                ha="center",
                va="center",
            )
        left += widths
    for i in np.flatnonzero(totals == 0):
        ax.text(50, i, "No detections", ha="center", va="center", color=MUTED)
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])


def _global_bars(kind, names, colors, counts, figsize):
    """Report feature numbers and their shares without inventing a grouping label."""
    total = int(counts.sum())
    isoforms = kind == "isoforms"
    default = (6.6, 3.3) if isoforms else (6.6, max(2.65, 0.48 * len(names) + 0.85))
    with mpl.rc_context(QC_STYLE):
        fig, ax = plt.subplots(figsize=figsize or default, layout="constrained")
        if not total:
            ax.set_axis_off()
            ax.text(0.5, 0.5, "No detections", ha="center", color=MUTED)
            return fig
        clean_axis(ax, grid="y" if isoforms else "x")
        unit = "genes" if isoforms else "transcripts"
        if isoforms:
            statistic = f"{100 * (1 - counts[0] / total):.1f}% with ≥2 isoforms"
        else:
            missing = counts[names.index("No model")] if "No model" in names else 0
            statistic = f"{100 * (1 - missing / total):.1f}% with a model"
        heading(ax, f"{total:,} detected {unit}", statistic)
        if isoforms:
            ax.bar(names, counts, width=0.61, color=colors)
            ax.set(
                xlabel="Detected isoforms per gene", ylabel="Genes", ylim=(0, counts.max() * 1.28)
            )
            ticks = ax.yaxis
        else:
            ax.barh(names, counts, height=0.55, color=colors)
            ax.invert_yaxis()
            ax.set(xlabel="Transcripts", xlim=(0, counts.max() * 1.45))
            ticks = ax.xaxis
        ticks.set_major_locator(MaxNLocator(nbins=5, integer=True))
        ticks.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        for i, count in enumerate(counts):
            pct = f"{100 * count / total:.1f}%"
            if isoforms:
                ax.annotate(
                    f"{count:,}  ({pct})",
                    (i, count),
                    xytext=(0, 5),
                    textcoords="offset points",
                    ha="center",
                    fontsize=8.5,
                )
            else:
                ax.annotate(
                    f"{count:,}  ({pct})",
                    (count, i),
                    xytext=(6, 0),
                    textcoords="offset points",
                    va="center",
                    fontsize=8.5,
                )
    return fig


def render(
    kind, adata, groupby, groups, layer, figsize, *, metrics=None, min_counts=1, palette=None
):
    """QC figures use a common group axis, physical margins and palette."""
    panels = {}
    if kind == "metrics":
        labels, sizes, panels = _summaries(adata, layer, groupby, groups, metrics)
        unit = observation_unit(adata)
    elif kind == "isoforms":
        _, labels, matrix = _qc.isoforms_per_gene(adata, groupby, groups, min_counts, layer)
        unit, title = "Genes", "Detected isoforms per gene"
        names, palette, composition = _composition(kind, matrix)
    else:
        lengths, biotypes = _qc.annotations(adata, lengths=kind == "lengths")
        labels, matrix = _qc.detected(adata, groupby, groups, min_counts, layer)
        if kind == "lengths":
            unit = "Matched / total"
            sizes, values = [], []
            for start, end in zip(matrix.indptr[:-1], matrix.indptr[1:], strict=True):
                kb = lengths.to_numpy()[matrix.indices[start:end]] / 1000
                sizes.append(f"{np.isfinite(kb).sum():,} / {len(kb):,}")
                values.append(_quantiles(kb))
            panels["Spliced length (kb)"] = values
        else:
            unit, title = "Transcripts", "Biotypes of detected transcripts"
            names, palette, composition = _composition(kind, matrix, biotypes)
    if groupby is None and not panels:
        return _global_bars(kind, names, palette, composition[0], figsize)
    if panels:
        handles = [
            Line2D([], [], marker="o", ms=5, mfc="white", mec=INK, lw=0, label="Median"),
            Line2D([], [], color=MUTED, lw=7, solid_capstyle="butt", label="Middle 50%"),
            Line2D([], [], color=MUTED, lw=1.5, label="5th–95th percentile"),
        ]
    else:
        sizes = [f"{n:,}" for n in composition.sum(axis=1)]
        handles = [
            Patch(color=color, label=name) for name, color in zip(names, palette, strict=True)
        ]
    colors = group_colors(adata, groupby, labels, palette if kind == "metrics" else None)
    text = [
        fill(str(g).replace("–\n", "–").replace("\n", " "), 26, break_on_hyphens=False)
        for g in labels
    ]
    rows = len(labels)
    cols = max(1, len(panels))
    gap, bottom = 0.26, 0.37
    grouping = "Group" if groupby is None else str(groupby).replace("_", " ").capitalize()
    longest = max(len(line) for s in [grouping, *text] for line in s.split("\n"))
    left = 1.52 + 0.074 * longest
    width = figsize[0] if figsize else left + max(7.05, 1.76 * cols)
    key_labels = [h.get_label() for h in handles] or [""]
    key_width = max(len(line) for s in key_labels for line in s.split("\n")) * 0.066 + 0.55
    ncols = max(1, min(len(handles), int(width / key_width)))
    key_rows = np.ceil(len(key_labels) / ncols) * (1 + max(s.count("\n") for s in key_labels))
    top = 0.72 + 0.21 * (key_rows - 1)
    extra_lines = max(s.count("\n") for s in text)
    height = figsize[1] if figsize else top + bottom + rows * (0.41 + 0.15 * extra_lines)
    span = (width - left - 0.23 - gap * (cols - 1)) / cols
    h = height - top - bottom
    if span < 1.12 or h < (0.18 + 0.14 * extra_lines) * rows:
        raise ValueError("Increase figsize to leave room for the QC panels.")
    with mpl.rc_context(QC_STYLE):
        fig = plt.figure(figsize=(width, height), layout="none")
        key = fig.add_axes([0, bottom / height, 1, h / height])
        key.set_axis_off()
        key.set(xlim=(0, width), ylim=(rows - 0.5, -0.5))
        key.set_title(
            grouping,
            fontsize=9,
            loc="left",
            x=0.16 / width,
            pad=10,
        )
        key.set_title(
            unit,
            loc="right",
            x=(left - 0.18) / width,
            fontsize=8,
            color=MUTED,
            pad=10,
            fontweight="normal",
        )
        for i, (name, number, color) in enumerate(zip(text, sizes, colors, strict=True)):
            key.barh(i, 0.05, height=0.64, left=0.055, color=color)
            key.text(0.16, i, name, va="center", fontsize=8.5)
            key.text(left - 0.18, i, number, ha="right", va="center", color=MUTED, fontsize=8.5)
        for k in range(cols):
            ax = fig.add_axes(
                [(left + k * (span + gap)) / width, bottom / height, span / width, h / height]
            )
            ax.set(ylim=key.get_ylim(), yticks=[])
            ax.spines[:].set_visible(False)
            ax.set_axisbelow(True)
            ax.tick_params(length=0, labelsize=8, colors=MUTED, pad=7)
            if panels:
                title = list(panels)[k]
                _intervals(ax, title, panels[title], colors)
            else:
                _bars(ax, title, names, palette, composition)
        if handles:
            fig.legend(
                handles=handles,
                loc="upper center",
                bbox_to_anchor=(0.5, 1 - 0.04 / height),
                ncols=ncols,
                fontsize=8.5,
                handlelength=1.45,
                frameon=False,
                handletextpad=0.6,
                columnspacing=1.7,
            )
    return fig
