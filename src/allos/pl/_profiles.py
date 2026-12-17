"""Render supplied genomic depth and junction support on a shared transcript axis."""

from collections.abc import Mapping
from itertools import cycle

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .. import get
from .._events import select
from ..transcript_data import TranscriptData
from ._scale import _scale, validate_scale
from ._style import GRID, INK, ISOFORM_COLORS, MUTED, STYLE, _span, display, group_colors
from ._tracks import differences, draw_model


def _values(table, name):
    if any(dtype.kind not in "iuf" for dtype in table.dtypes):
        raise ValueError(f"{name} must be numeric.")
    values = table.to_numpy(dtype=float, na_value=np.nan)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError(f"{name} must be finite and non-negative.")
    return values


def _inputs(depth, junctions, ylim):
    if not isinstance(depth, pd.DataFrame) or depth.empty:
        raise ValueError("depth must be a non-empty DataFrame.")
    groups = depth.columns
    if isinstance(groups, pd.MultiIndex) or not groups.is_unique or groups.hasnans:
        raise ValueError("depth columns must be unique group labels without missing values.")
    idx = depth.index
    if (
        idx.dtype.kind not in "iu"
        or not idx.is_unique
        or not idx.is_monotonic_increasing
        or idx[0] < 0
    ):
        raise ValueError("Use strictly increasing zero-based integer positions as the depth index.")
    values = _values(depth, "depth")
    peaks = values.max(axis=0)
    if ylim is None:
        limits = np.where(peaks > 0, peaks, 1)
    else:
        if isinstance(ylim, Mapping):
            ylim = [ylim.get(g, np.nan) for g in groups]
        limits = np.broadcast_to(np.asarray(ylim, dtype=float), peaks.shape)
        if not np.isfinite(limits).all() or np.any(limits <= 0) or np.any(limits < peaks):
            raise ValueError("ylim must provide a positive upper bound for every depth track.")
    arcs = {key: [] for key in groups}
    if junctions is not None:
        cols = ["group", "start", "end", "count"]
        if (
            not isinstance(junctions, pd.DataFrame)
            or not junctions.columns.is_unique
            or not set(cols).issubset(junctions.columns)
        ):
            raise ValueError("junctions needs group, start, end and count columns.")
        if junctions.duplicated(cols[:3]).any():
            raise ValueError("Aggregate duplicate junctions within each group before plotting.")
        if not junctions.empty:
            numeric = _values(junctions[cols[1:]], "Junction positions and counts")
            if (numeric[:, :2] % 1).any():
                raise ValueError("Junction boundaries must be integer positions.")
        for group, a, b, count in junctions[cols].itertuples(index=False, name=None):
            if group not in arcs:
                raise ValueError(f"Unknown junction group {group!r}.")
            if not idx[0] <= a < b <= idx[-1] + 1:
                raise ValueError("Junctions must be nonempty half-open intervals within depth.")
            if count > 0:
                arcs[group].append((int(a), int(b), float(count)))
    return values.T, limits, arcs


def _arcs(ax, rows, scale, peak, known, shared):
    """Separate cassette-spanning arcs from the two flanking junctions."""
    t = np.linspace(0, 1, 70)
    width = ax.get_position().width * ax.figure.get_figwidth()
    occupied = []
    for a, b, n in sorted(rows, key=lambda x: -x[2]):
        u, v = np.interp([a, b], *scale)
        minor = (a, b) not in known and n < 0.05 * peak
        if minor:
            height, color = 0.086, "#533976"
        elif (a, b) in shared:
            height, color = 0.94, "#7b869a"
        elif any(a <= lo and hi <= b and (a, b) != (lo, hi) for lo, hi in known):
            height, color = 0.85, "#763985"
        else:
            height, color = 0.57, "#533976"
        ax.plot(
            u + (v - u) * t,
            4 * t * (1 - t) * height,
            lw=0.5 + 1.15 * min(n / peak, 1),
            color=color,
            zorder=3,
        )
        if minor:
            continue
        x = (u + v) / 2
        y = height + (0.19 if height > 0.8 else 0.06)
        label = f"{n:g}"
        half = (_span([label], 8.1) + 0.04) / (2 * width)
        if any(abs(x - i) < half + j and abs(y - k) < 0.26 for i, j, k in occupied):
            continue
        occupied.append((x, half, y))
        ax.text(
            x,
            y,
            label,
            ha="center",
            va="center",
            size=8.1,
            color=color,
            zorder=4,
            bbox=dict(fc="white", ec="none", alpha=0.9, pad=0.17),
        )


def coverage_tracks(
    adata,
    gene,
    *,
    depth,
    junctions=None,
    transcripts=None,
    top_n=2,
    layer="counts",
    intron_scale="auto",
    highlight=False,
    palette=None,
    ylim=None,
    group_labels=None,
    subtitle=None,
    note=None,
    figsize=None,
    show=None,
):
    """Plot precomputed depth and optional splice support without opening a BAM.

    Use an annotated AnnData or TranscriptData. Depth columns are group names in
    display order. Each nonnegative value applies from its zero-based integer
    index to the next index, with the final row spanning one base. Include zero
    rows for uncovered stretches. Supply one chromosome at a time in the same
    assembly as the annotation, in ascending genomic order for either strand.

    Junctions have columns group, start, end and count. Coordinates are zero-based
    half-open introns. Fractional support is allowed. Heights are schematic and
    line widths scale with support relative to each track's depth range. Labels
    omit overlapping values and novel junctions below 5% of the upper depth bound.

    By default each track scales to its maximum. Use a single upper bound in
    ylim for a common scale, or a mapping per group. group_labels maps column
    names to optional descriptions. top_n uses pooled usage or standalone GTF
    order. Explicit transcripts override top_n. Shading follows highlight.
    """
    validate_scale(intron_scale)
    values, limits, arcs = _inputs(depth, junctions, ylim)
    td = adata if isinstance(adata, TranscriptData) else get.transcripts(adata, gene=gene)
    models = select(adata, gene, None, transcripts, top_n, None, layer, None if td is adata else td)
    if len({(m["chrom"], m["strand"]) for m in models.values()}) != 1:
        raise ValueError("Select models on a single chromosome and strand.")
    chrom = next(iter(models.values()))["chrom"]
    for table in (depth, junctions):
        if table is not None and table.attrs.get("chrom", chrom) != chrom:
            raise ValueError("The track chromosome differs from the selected transcript models.")
    factors = (
        depth.attrs.get("scale", {}) if depth.attrs.get("normalization") == "per_1000_cells" else {}
    )
    ids = list(models)
    names = [td.get_transcript_info(t)["transcript_name"] for t in ids]
    names = [
        t if not n or n == "unknown" or names.count(n) > 1 else n
        for t, n in zip(ids, names, strict=True)
    ]
    spans = differences(models, ids, highlight)
    junction_sets = [set(map(tuple, m["junctions"])) for m in models.values()]
    known, shared = set.union(*junction_sets), set.intersection(*junction_sets)
    left = min(m["span"][0] for m in models.values())
    right = max(m["span"][1] for m in models.values())
    positions = depth.index.to_numpy(dtype=np.int64)
    if positions[0] >= right or positions[-1] < left:
        raise ValueError("Depth and transcript model coordinates do not overlap.")
    padding = max(0, left - positions[0], positions[-1] + 1 - right)
    scale = _scale(models, intron_scale=intron_scale, padding=padding)
    groups = depth.columns.tolist()
    colors = group_colors(None, None, groups, palette)
    if group_labels is not None and not isinstance(group_labels, Mapping):
        raise TypeError("group_labels must be a mapping.")
    desc = [str((group_labels or {}).get(g, "")) for g in groups]
    if subtitle is None:
        unit = "Depth per 1,000 cells" if factors else "Depth range at left"
        subtitle = unit + ("  ·  Junction counts above arcs" if any(arcs.values()) else "")
    title = "Read coverage and splice junctions" if any(arcs.values()) else "Read coverage"
    with mpl.rc_context(STYLE):
        margin = max(
            1.48,
            _span(list(map(str, groups)), 11) + 0.4,
            _span(names, 9.4) + 0.3,
            _span([s for d in desc for s in d.split("\n")], 8.55) + 0.35,
        )
        header = 0.72
        model_height = 0.39 * len(models) + 0.13
        footer = 0.138 + model_height + 0.31 + (0.245 if note else 0)
        w, h = figsize or (margin + 6.32, header + 0.756 * len(groups) + footer)
        width = w - margin - 0.14
        row = (h - header - footer) / len(groups)
        if width < 2.8 or row < 0.58:
            raise ValueError("Increase figsize to fit the group labels and genomic tracks.")
        fig = plt.figure(figsize=(w, h), facecolor="white", layout="none")

        def text(x, y, label, size, **kwargs):
            fig.text(x / w, 1 - y / h, label, fontsize=size, va="top", **kwargs)

        def lane(top, height):
            ax = fig.add_axes([margin / w, 1 - (top + height) / h, width / w, height / h])
            ax.set_axis_off()
            return ax

        try:
            text(0.35, 0.095, str(gene), 13.4, style="italic", weight="bold")
            text(0.64 + _span([str(gene)], 14.5), 0.117, title, 11.3, weight="bold")
            text(0.35, 0.407, subtitle, 9.7, color=MUTED)
            for i, g in enumerate(groups):
                ax = lane(header + i * row, row - 0.028)
                ax.set(xlim=(0, 1), ylim=(0, 1.33))
                ax.axhline(0.006, color="#b5c5ce", lw=0.63)
                sites = np.r_[0, np.flatnonzero(np.diff(values[i])) + 1]
                x = np.interp(np.r_[positions[sites], positions[-1] + 1], *scale)
                y = np.r_[values[i, sites], values[i, -1]] / limits[i]
                ax.fill_between(x, 0, y, step="post", color=colors[i], alpha=0.85, lw=0)
                for a, b, secondary in spans or ():
                    ax.axvspan(
                        *np.interp([a, b], *scale),
                        color="#f7c969",
                        alpha=0.07 if secondary else 0.14,
                        lw=0,
                        zorder=-2,
                    )
                ax.text(
                    -0.045,
                    0.675 if desc[i] else 0.5,
                    str(g),
                    ha="right",
                    va="center",
                    weight="bold",
                    size=10.1,
                    color=INK,
                )
                if desc[i]:
                    ax.text(
                        -0.045,
                        0.305,
                        desc[i],
                        ha="right",
                        va="center",
                        linespacing=1.03,
                        fontsize=8.55,
                        color=MUTED,
                    )
                ax.text(
                    0.005, 1.13, f"0–{limits[i]:g}", color=MUTED, ha="left", va="center", size=8.25
                )
                ax.plot([0.105, 1], [1, 1], color=GRID, lw=0.4, zorder=-1, ls=(0, (2, 3)))
                # Compare raw junction counts with a depth bound in the same units.
                _arcs(ax, arcs[g], scale, limits[i] / factors.get(g, 1), known, shared)
            top = header + len(groups) * row
            ax = lane(top + 0.03, model_height)
            ax.set(xlim=(0, 1), ylim=(len(ids) - 0.32, -0.65))
            for i, (model, name, col) in enumerate(
                zip(models.values(), names, cycle(ISOFORM_COLORS), strict=False)
            ):
                draw_model(ax, model, col, scale, i)
                ax.text(-0.045, i, name, ha="right", va="center", color=INK, fontsize=9.4)
            model = next(iter(models.values()))
            chrom = model["chrom"]
            if chrom.isdecimal() or chrom in {"X", "Y", "M", "MT"}:
                chrom = "chr" + chrom
            a, b = ("5′", "3′") if model["strand"] == 1 else ("3′", "5′")
            y = top + model_height + 0.108
            text(margin, y, f"{a}    {scale[0][0] + 1:,}", 8.4, color=MUTED)
            text(margin + width / 2, y, chrom, 8.4, ha="center", color=MUTED)
            text(margin + width, y, f"{scale[0][-1]:,}    {b}", 8.4, ha="right", color=MUTED)
            if note:
                text(margin + width / 2, y + 0.27, note, 8.65, ha="center", color=MUTED)
            return display(fig, show, fig.axes)
        except Exception:
            plt.close(fig)
            raise
