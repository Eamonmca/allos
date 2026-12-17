"""Align transcript structures with their protein products on a shared residue scale."""

from itertools import cycle, islice

import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator

from .. import get
from .._events import models_for
from .._usage import usage
from ._style import INK, ISOFORM_COLORS, MUTED, STYLE, _span
from ._tracks import draw_tracks


def _lanes(features, width, limit, *, compact=False):
    """Separate overlapping intervals and labels, keeping residue coordinates exact."""
    ends, marks = [], []
    for hit in features.sort_values("start", kind="stable").itertuples():
        lo, hi = hit.start - 1, hit.end
        interval = str(hi) if lo + 1 == hi else f"{lo + 1}–{hi}"
        label = f"{hit.label}  {interval}"
        if compact:
            if hit.feature_type == "comparison":
                label = interval
            elif _span([label], 8.5) + 0.045 > (hi - lo) * width / limit:
                label = hit.label
        half = (_span([label], 8.5) + 0.06) * limit / (2 * width)
        if half > limit / 2:
            raise ValueError("Increase figsize to fit protein feature labels.")
        x = min(limit - half, max(half, (lo + hi) / 2))
        left = min(lo, x - half)
        lane = next((i for i, end in enumerate(ends) if end < left), len(ends))
        if lane == len(ends):
            ends.append(0)
        ends[lane] = max(hi, x + half)
        marks.append((lane, lo, hi, x, label, hit.status == "candidate"))
    return max(1, len(ends)), marks


def _axis(ax, limit, features):
    note = "Amino acid position"
    if features.empty:
        note += " · no features shown"
    elif features.status.eq("candidate").any():
        note += " · hatched candidates"
    ax.annotate(
        note,
        (limit / 2, -0.5),
        xytext=(0, 27),
        textcoords="offset points",
        ha="center",
        color=MUTED,
    )
    ax.plot([0, limit], [-0.5, -0.5], color=MUTED, lw=0.85, marker="|", ms=5, clip_on=False)
    ticks = MaxNLocator(nbins=5, integer=True).tick_values(0, limit)
    labels = [(0, "N   1", "left"), (limit, f"{limit:,}   C", "right")]
    for t in ticks:
        if limit * 0.12 < t < limit * 0.86:
            ax.plot(t, -0.5, marker="|", ms=4, color=MUTED, clip_on=False)
            labels.append((t, f"{t:,.0f}", "center"))
    for position, text, align in labels:
        ax.annotate(
            text,
            (position, -0.5),
            xytext=(0, 5),
            textcoords="offset points",
            ha=align,
            color=MUTED,
            fontsize=8,
        )


def _missing(status):
    return {
        "no_cds": "No annotated CDS",
        "no_model": "No GTF match",
        "invalid_cds": "Invalid CDS",
        "unknown_phase": "Unknown CDS phase",
    }.get(status, "No protein length")


def _track(ax, i, row, color, lanes, marks, height, show_empty):
    if pd.isna(row.aa_length) or not row.aa_length:
        reason = _missing(row.status)
        ax.text(
            0.5,
            i,
            reason,
            transform=ax.get_yaxis_transform(),
            va="center",
            ha="center",
            color=MUTED,
        )
        return
    length = row.aa_length
    spacing = 0.49 / height
    y0 = i - (lanes - 1) * spacing / 2
    for lane in range(lanes):
        y = y0 + lane * spacing
        ax.add_patch(
            Rectangle(
                (0, y - 0.058 / height), length, 0.116 / height, color=color, alpha=0.32, lw=0
            )
        )
        ax.plot([0, length], [y, y], color=color, lw=1.35, solid_capstyle="butt")
    if not marks and show_empty:
        ax.text(
            length / 2,
            i - 0.22 / height,
            "No features shown",
            color=MUTED,
            ha="center",
            va="center",
            fontsize=8.5,
        )
    for lane, lo, hi, x, label, candidate in marks:
        y = y0 + lane * spacing
        ax.add_patch(
            Rectangle(
                (lo, y - 0.125 / height),
                hi - lo,
                0.25 / height,
                facecolor=color,
                edgecolor=INK,
                linewidth=0.65,
                hatch="////" if candidate else None,
                zorder=3,
            )
        )
        ax.text(
            x, y - 0.22 / height, label, fontsize=8.5, va="center", ha="center", parse_math=False
        )
    suffix = " · partial" if row.status == "partial_cds" else ""
    ax.text(0, i + 0.43, f"{length:,} aa{suffix}", color=MUTED, va="center", fontsize=8)
    if pd.notna(row.protein_id):
        ax.text(
            1,
            i + 0.43,
            row.protein_id,
            parse_math=False,
            transform=ax.get_yaxis_transform(),
            va="center",
            ha="right",
            fontsize=8.5,
        )


def proteins(
    adata,
    gene,
    groupby=None,
    *,
    transcripts=None,
    top_n=2,
    groups=None,
    layer="counts",
    include_candidates=False,
    layout="side",
    highlight=False,
    intron_scale="auto",
    figsize=None,
):
    """Compare transcripts and their annotated protein products, returning a Figure.

    Select transcripts by mean usage as in pl.transcripts, or supply exact IDs
    in display order. The default layout="side" places proteins to the right
    of the GTF models on a shared N-to-C axis. With layout="linked", each
    protein sits above its transcript. Ribbons map complete codons to coding
    exons. On the minus strand residue numbers decrease from left to right.

    Residue positions are one-based and inclusive. Overlapping features use
    separate lanes. Set include_candidates=True to show unreviewed features
    with hatching (side) or dashed outlines (linked). A bare track does not
    imply the absence of a domain. In linked plots, a bracket spans a
    comparison interval. Dark teal marks a feature containing that interval.
    """
    if layout not in ("side", "linked"):
        raise ValueError("layout must be 'side' or 'linked'.")
    data = usage(
        adata, gene, groupby, transcripts=transcripts, top_n=top_n, groups=groups, layer=layer
    )
    ids = data.ids
    td = get.transcripts(adata, gene=gene) if layout == "linked" else None
    models = models_for(adata, data, gene, td)
    products = get.proteins(adata, transcripts=ids).set_index("transcript_id").loc[ids]
    features = get.protein_features(adata, transcripts=ids, include_candidates=include_candidates)
    colors = list(islice(cycle(ISOFORM_COLORS), len(ids)))
    limit = max(1, int(products.aa_length.fillna(0).max()))
    if layout == "linked":
        from ._linked import linked

        return linked(
            gene, td, models, products, features, colors, limit, highlight, intron_scale, figsize
        )
    min_left = max(2.55, _span(ids, 8.5) + 0.70)
    min_right = max(2.95, _span(list(products.protein_id.dropna()) or [""], 8.5) + 1.06)
    w = max(7.85, min_left + min_right + 0.85) if figsize is None else figsize[0]
    left = max(min_left, (w - 0.85) * 0.45)
    right = w - left - 0.85
    if right < min_right:
        left, right = w - min_right - 0.85, min_right
    if left < min_left - 1e-6:
        raise ValueError("Increase figsize to fit transcript and protein labels.")
    rows = [_lanes(features[features.transcript_id == tid], right, limit) for tid in ids]
    extra = 0.49 * (max(n for n, _ in rows) - 1)
    h = len(ids) * (1.14 + extra) + 1.24 if figsize is None else figsize[1]
    row_height = (h - 1.24) / len(ids)
    if row_height < 0.86 + extra:
        raise ValueError("Increase figsize to fit protein features.")
    with mpl.rc_context({**STYLE, "hatch.linewidth": 0.55}):
        fig = plt.figure(figsize=(w, h), layout="none")
        rna = fig.add_axes([0.2 / w, 0.25 / h, left / w, 1 - 1.24 / h])
        aa = fig.add_axes([(left + 0.65) / w, 0.25 / h, right / w, 1 - 1.24 / h])
        try:
            draw_tracks(rna, gene, ids, models, colors, highlight, intron_scale)
            aa.set(xlim=(0, limit), ylim=rna.get_ylim())
            aa.set_axis_off()
            aa.set_title("Protein", fontsize=13, pad=41)
            if products.aa_length.fillna(0).gt(0).any():
                _axis(aa, limit, features)
            for i, row in enumerate(products.itertuples()):
                _track(aa, i, row, colors[i], *rows[i], row_height, not features.empty)
            return fig
        except Exception:
            plt.close(fig)
            raise
