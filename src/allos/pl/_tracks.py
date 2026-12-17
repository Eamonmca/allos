"""One transcript axis for grouped plots, maps and standalone diagrams."""

from itertools import cycle

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

from .._events import TYPES, compare, select
from ._scale import _scale, secondary_ends, validate_scale
from ._style import INK, ISOFORM_COLORS, MUTED, STYLE

CDS_HEIGHT = 0.41


def differences(models, ids, highlight):
    """Only mark annotated exonic differences among the selected models."""
    if highlight is False:
        return None
    if highlight is not True and (not isinstance(highlight, str) or highlight not in TYPES):
        raise ValueError(f"highlight must be True, False or an event code from {sorted(TYPES)}.")
    if len(ids) < 2 or any(t not in models for t in ids):
        raise ValueError(
            "Highlighting requires at least two displayed transcripts, all with matching models."
        )
    if highlight is True:
        # A base differs among the selected paths iff it differs from the
        # first path in at least one of the others. No all-pairs expansion.
        intervals = []
        for t in ids[1:]:
            changes = compare({k: models[k] for k in (ids[0], t)})
            intervals.extend(changes.regions)
    else:
        changes = compare({t: models[t] for t in ids})
        intervals = changes.loc[changes.event_type == highlight, "regions"]
    spans = []
    for start, end in sorted(item for parts in intervals for item in parts):
        if spans and start <= spans[-1][1]:
            spans[-1] = (spans[-1][0], max(end, spans[-1][1]))
        else:
            spans.append((start, end))
    # Only contextualise terminal extensions when there is also a splice
    # difference. A requested event type always receives full emphasis.

    secondary = secondary_ends({k: models[k] for k in ids}) if highlight is True else []
    return [(lo, hi, any(a <= lo and hi <= b for a, b in secondary)) for lo, hi in spans]


def standalone(
    adata,
    gene,
    groupby,
    *,
    transcripts,
    transcript_data,
    top_n,
    groups,
    layer,
    figsize,
    intron_scale,
    highlight,
    ax=None,
    show_axis=True,
    label_event=None,
):
    models = select(adata, gene, groupby, transcripts, top_n, groups, layer, transcript_data)
    if len({(m["chrom"], m["strand"]) for m in models.values()}) != 1:
        raise ValueError("All models must share a chromosome and strand.")
    ids = list(models)
    with mpl.rc_context(STYLE):
        owned = ax is None
        if owned:
            pad = 0.98 if show_axis else 0.13
            w, h = figsize or (7, pad + 0.24 + 1.02 * len(ids))
            if w <= 0.6 or h <= pad + 0.22:
                raise ValueError("Increase figsize to fit model labels.")
            fig = plt.figure(figsize=(w, h), layout="none")
            ax = fig.add_axes([0.25 / w, 0.21 / h, 1 - 0.5 / w, 1 - (pad + 0.21) / h])
        elif figsize is not None:
            raise ValueError("Omit figsize when passing ax.")
        try:
            draw_tracks(
                ax,
                gene,
                ids,
                models,
                cycle(ISOFORM_COLORS),
                highlight,
                intron_scale,
                show_axis=show_axis,
                label_event=label_event,
            )
            return ax.figure
        except Exception:
            if owned:
                plt.close(fig)
            raise


def _event_region(models, ids, code):
    if not isinstance(code, str) or code not in TYPES:
        raise ValueError(f"label_event must be an event code from {sorted(TYPES)}.")
    spans = differences(models, ids, code)
    if len(spans) != 1:
        raise ValueError(f"label_event={code!r} needs one distinct region, found {len(spans)}.")
    start, stop, _ = spans[0]
    for row, tid in enumerate(ids):
        if any(lo <= start and stop <= hi for lo, hi in models[tid]["exons"]):
            return row, start, stop
    raise ValueError("Choose a label_event region within a single exon.")


def draw_tracks(
    ax,
    gene,
    ids,
    models,
    colors,
    highlight=False,
    intron_scale="auto",
    *,
    show_axis=True,
    label_event=None,
    compact=False,
):
    """Align the exon midlines with the centres of the quantitative rows."""
    validate_scale(intron_scale)
    spans = differences(models, ids, highlight)
    event = _event_region(models, ids, label_event) if label_event is not None else None
    n = len(ids)
    ax.set(xlim=(0, 1), ylim=(n - 0.5, -0.5))
    ax.set_axis_off()
    if show_axis:
        ax.set_title(str(gene), fontstyle="italic", fontsize=14, pad=41)
    else:
        ax.set_ylim(n - 0.32, -0.46)
    if models:
        ends, x = _scale(models, intron_scale=intron_scale)
    if models and show_axis:
        model = next(iter(models.values()))
        forward = model["strand"] == 1
        chrom = model["chrom"]
        if chrom.isdecimal() or chrom in {"X", "Y", "M", "MT"}:
            chrom = f"chr{chrom}"
        span = f"{chrom} · {(ends[-1] - ends[0]) / 1000:.1f} kb"
        if intron_scale != 1:
            span += " · schematic"
        ax.annotate(
            span, (0.5, -0.5), xytext=(0, 27), textcoords="offset points", ha="center", color=MUTED
        )
        ax.plot([0, 1], [-0.5, -0.5], color=MUTED, lw=0.85, marker="|", ms=5, clip_on=False)
        for side, pos in enumerate((ends[0] + 1, ends[-1])):
            label = "5′" if forward == (side == 0) else "3′"
            ax.annotate(
                f"{label}   {pos:,}" if side == 0 else f"{pos:,}   {label}",
                (side, -0.5),
                xytext=(0, 5),
                textcoords="offset points",
                ha="left" if side == 0 else "right",
                color=MUTED,
                fontsize=8,
            )

    for i, (tid, color) in enumerate(zip(ids, colors, strict=False)):
        if tid not in models:
            ax.text(0.5, i, tid, color=color, va="center", ha="center")
            if models:
                ax.text(
                    0.5, i + 0.21, "No GTF match", color=MUTED, fontsize=8, va="center", ha="center"
                )
            continue
        model = models[tid]
        draw_model(ax, model, color, (ends, x), i, spans)
        length = np.diff(model["exons"], axis=1).sum()
        if compact:
            ax.text(0.5, i + 0.45, tid, ha="center", va="center", fontsize=8.5)
            continue
        if not show_axis:
            ax.text(0, i + 0.47, tid, ha="left", va="center", size=8.75, color=MUTED)
            ax.text(1, i + 0.47, f"{length:,} nt", ha="right", va="center", size=8.75, color=MUTED)
            continue
        ax.text(0, i + 0.43, f"{length / 1000:.2f} kb", color=MUTED, va="center", fontsize=8)
        ax.text(1, i + 0.43, tid, ha="right", va="center", fontsize=8.5)

    if event:
        row, start, stop = event
        mid = np.interp((start + stop) / 2, ends, x)
        right = mid < 0.7
        ax.annotate(
            f"{stop - start:,} nt",
            (mid, row - 0.22),
            xytext=(mid + (0.063 if right else -0.063), row - 0.335),
            va="center",
            ha="left" if right else "right",
            fontsize=8.35,
            color=INK,
            arrowprops=dict(arrowstyle="-", lw=0.72, color=INK, shrinkB=0, shrinkA=1),
        )


def draw_model(ax, model, color, scale, i=0, spans=None, *, show_direction=True):
    """Draw each feature at the original or piecewise-linear shared scale."""
    ends, x = scale
    forward = model["strand"] == 1
    left, right = np.interp(model["span"], ends, x)
    ax.plot([left, right], [i, i], color=MUTED, lw=1.1)
    for feature, height in (("exons", 0.24 if model["cds"].size else 0.34), ("cds", CDS_HEIGHT)):
        for start, end in model[feature]:
            a, b = np.interp([start, end], ends, x)
            ax.add_patch(
                Rectangle(
                    (a, i - height / 2),
                    b - a,
                    height,
                    facecolor=color if spans is None else "#d7dfe4",
                    edgecolor=INK,
                    linewidth=0.55,
                    zorder=3,
                    clip_on=False,
                )
            )
            for lo, hi, secondary in spans or ():
                if lo >= end:
                    break
                if hi <= start:
                    continue
                lft, rgt = np.interp([max(lo, start), min(hi, end)], ends, x)
                ax.add_patch(
                    Rectangle(
                        (lft, i - height / 2),
                        rgt - lft,
                        height,
                        facecolor=(0.3 * np.array(mpl.colors.to_rgb(color)) + 0.7 * np.ones(3))
                        if secondary
                        else color,
                        edgecolor=INK,
                        linewidth=0.48,
                        zorder=3,
                        clip_on=False,
                    )
                )
    if not show_direction:
        return
    start, stop = (left, right) if forward else (right, left)
    ax.annotate(
        "",
        (stop, i + 0.28),
        (start, i + 0.28),
        arrowprops=dict(arrowstyle="->", color=MUTED, lw=0.9, shrinkA=0, shrinkB=0),
    )
