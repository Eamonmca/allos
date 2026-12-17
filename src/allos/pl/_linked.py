"""Show how a spliced coding sequence maps onto the corresponding protein."""

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Polygon, Rectangle
from matplotlib.ticker import MaxNLocator

from ._proteins import _lanes, _missing
from ._scale import _scale, validate_scale
from ._style import MUTED, STYLE, _span
from ._tracks import CDS_HEIGHT, differences, draw_model

TEAL = "#096961"
DASH = (0, (3, 1.8))


def _header(ax, gene, left, models, scale, schematic, features):
    ax.text(left, 0.31, gene, fontsize=14, fontstyle="italic", va="center", parse_math=False)
    if not models:
        return
    first = next(iter(models.values()))
    chrom = first["chrom"]
    if chrom.isdecimal() or chrom in {"X", "Y", "M", "MT"}:
        chrom = f"chr{chrom}"
    lo, hi = scale[0][[0, -1]]
    info = f"{chrom} · {(hi - lo) / 1000:.1f} kb"
    if schematic:
        info += " · schematic"
    ax.text(left, 0.72, info, color=MUTED, fontsize=8.5, va="center")
    forward = first["strand"] == 1
    note = "No features shown" if features.empty else ""
    if features.status.eq("candidate").any():
        note = "Dashed outlines mark candidates"
    ax.text(0.5, 0.38, note, ha="center", va="center", color=MUTED, fontsize=8.5)
    ax.text(0, 0.38, f"{lo + 1:,}", va="center", color=MUTED, fontsize=8.5)
    ax.text(1, 0.38, f"{hi:,}", ha="right", va="center", color=MUTED, fontsize=8.5)
    for x, label in enumerate(("5′", "3′") if forward else ("3′", "5′")):
        ax.text(x, 0.71, label, ha="center", va="center", color=MUTED)
    ends = (1, 0) if forward else (0, 1)
    ax.annotate(
        "",
        (ends[0], 0.71),
        (ends[1], 0.71),
        arrowprops=dict(arrowstyle="->", color=MUTED, lw=0.85, shrinkA=7, shrinkB=7),
    )


def _bands(ax, pos, y, length, width, marks, comparisons):
    """Keep short feature names readable and comparison spans distinct from domains."""
    occupied = []
    a, b = sorted((pos(0), pos(length)))
    lanes, domains = marks
    for lane in range(lanes):
        cy = y - 0.76 * lane
        ax.add_patch(Rectangle((a, cy - 0.18), b - a, 0.36, fc="#E4EAEB", ec="#52666C", lw=0.65))
    for x, text, dx in ((a, "N" if pos(0) == a else "C", -7), (b, "C" if pos(0) == a else "N", 7)):
        ax.annotate(
            text,
            (x, y),
            xytext=(dx, 0),
            textcoords="offset points",
            va="center",
            ha="center",
            color=MUTED,
            fontsize=8.5,
        )
    for lane, lo, hi, center, label, candidate in domains:
        cy = y - 0.76 * lane
        lft, rgt = sorted((pos(lo), pos(hi)))
        inline = _span([label], 8.5) + 0.035 <= (rgt - lft) * width
        contains = any(lo <= start and stop <= hi for _, start, stop, *_ in comparisons)
        ax.add_patch(
            Rectangle(
                (lft, cy - 0.18),
                rgt - lft,
                0.36,
                facecolor=TEAL if contains else "#ABE0D2",
                edgecolor="#AFEEE1" if contains and candidate else TEAL,
                lw=0.85,
                ls=DASH if candidate else "-",
            )
        )
        # Retain exact endpoints on narrow intervals. Place tight labels above the band.
        if inline:
            x = (lft + rgt) / 2
        else:
            x, cy = pos(center), cy - 0.38
            half = (_span([label], 8.5) + 0.08) / width / 2
            occupied.append((x - half, x + half))
        ax.text(
            x,
            cy,
            label,
            fontsize=8.5,
            ha="center",
            va="center",
            parse_math=False,
            color="white" if contains and inline else None,
        )
    top = y - 0.76 * (lanes - 1) - 0.18
    above = 0.35 if occupied else 0
    for lane, lo, hi, center, label, candidate in comparisons:
        lft, rgt = sorted((pos(lo), pos(hi)))
        cy = top - 0.15 - lane * 0.52 - above
        ax.plot(
            [lft, lft, rgt, rgt],
            [cy + 0.1, cy, cy, cy + 0.1],
            lw=1,
            color=TEAL,
            ls=DASH if candidate else "-",
        )
        half = (_span([label], 8.5) + 0.08) / width / 2
        x = pos(center)
        ax.text(x, cy - 0.16, label, fontsize=8.5, color=TEAL, ha="center", va="center")
        occupied.append((min(lft, x - half), max(rgt, x + half)))
    ticks = MaxNLocator(nbins=5, integer=True).tick_values(0, length)
    for t in ticks:
        x = pos(t - 0.5)
        if not (a + 0.16 / width < x < b - 0.16 / width) or any(
            lo - 0.15 / width < x < hi + 0.15 / width for lo, hi in occupied
        ):
            continue
        ax.plot([x, x], [top, top - 0.08], color=MUTED, lw=0.65)
        ax.text(x, top - 0.23, f"{int(t):,}", fontsize=8, ha="center", va="center", color=MUTED)


def _ribbons(ax, pos, scale, blocks, y, exon, color):
    # Accumulate bases, not rounded amino acids. A split codon contributes
    # fractions of the same residue to the ribbons on both sides of an intron.
    used = 0
    for start, end in blocks:
        a, b = np.interp([start, end], *scale)
        nxt = used + end - start
        u, v = sorted((pos(used / 3), pos(nxt / 3)))
        ax.add_patch(
            Polygon(
                [
                    (a, exon - CDS_HEIGHT / 2),
                    (b, exon - CDS_HEIGHT / 2),
                    (v, y + 0.18),
                    (u, y + 0.18),
                ],
                fc=color,
                ec="none",
                alpha=0.19,
                zorder=0,
            )
        )
        used = nxt


def linked(gene, td, models, products, features, colors, limit, highlight, intron_scale, figsize):
    """One linear protein ruler and one genomic scale across all rows."""
    ids = list(products.index)
    validate_scale(intron_scale)
    spans = differences(models, ids, highlight)
    scale = _scale(models, intron_scale=intron_scale) if models else None
    names = {t: td.get_transcript_info(t)["transcript_name"] for t in models}
    margin = max(1.95, _span(ids, 8.5) + 0.4, _span([*names.values(), str(gene)], 11) * 1.12 + 0.32)
    w = max(8.35, margin + 5.25) if figsize is None else figsize[0]
    width = w - margin - 0.24
    if width < 4.0:
        raise ValueError("Increase figsize to fit linked protein tracks.")
    rows = []
    extra = 0
    for tid in ids:
        hits = features[features.transcript_id == tid]
        compare = hits.feature_type.eq("comparison")
        marks = _lanes(hits[~compare], width, limit, compact=True)
        count, brackets = _lanes(hits[compare], width, limit, compact=True)
        rows.append((marks, brackets))
        outside = any(
            _span([label], 8.5) + 0.035 > (hi - lo) * width / limit
            for _, lo, hi, _, label, _ in marks[1]
        )
        pad = 0.35 if outside and brackets else 0
        extra = max(extra, (marks[0] - 1) * 0.76 + (count - 1) * 0.52 + pad)
    units = 1 + (2.34 + extra) * len(ids)
    h = units * 0.64 if figsize is None else figsize[1]
    if h < units * 0.55:
        raise ValueError("Increase figsize to fit protein features.")
    with mpl.rc_context(STYLE):
        fig = plt.figure(figsize=(w, h), layout="none")
        ax = fig.add_axes([margin / w, 0, width / w, 1])
        ax.set(xlim=(0, 1), ylim=(units, 0))
        ax.set_axis_off()
        left = (0.12 - margin) / width
        try:
            _header(ax, gene, left, models, scale, intron_scale != 1, features)
            for i, row in enumerate(products.itertuples()):
                tid = row.Index
                y = 1.78 + i * (2.34 + extra) + extra
                exon = y + 0.98
                name = names.get(tid, "unknown")
                if name != "unknown":
                    ax.text(
                        left,
                        y - 0.14,
                        name,
                        weight="bold",
                        fontsize=10.7,
                        va="center",
                        parse_math=False,
                    )
                ax.text(left, exon, tid, fontsize=8.5, color=MUTED, va="center", parse_math=False)
                if tid in models:
                    draw_model(ax, models[tid], colors[i], scale, exon, spans, show_direction=False)
                if pd.isna(row.aa_length) or not row.aa_length:
                    ax.text(0.5, y, _missing(row.status), ha="center", va="center", color=MUTED)
                    continue
                length = int(row.aa_length)
                suffix = " · partial" if row.status == "partial_cds" else ""
                ax.text(left, y + 0.2, f"{length:,} aa{suffix}", va="center", color=MUTED)
                forward = models[tid]["strand"] == 1

                def pos(r, forward=forward):
                    return r / limit if forward else 1 - r / limit

                _bands(ax, pos, y, length, width, *rows[i])
                blocks = td.protein_to_genome(tid, 1, length)
                _ribbons(ax, pos, scale, blocks, y, exon, colors[i])
            return fig
        except Exception:
            plt.close(fig)
            raise
