"""Draw the same full-colour transcript rows for every plot."""

import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle

from .. import get
from ..transcript_data import MODELS, TranscriptData
from ._style import INK, MUTED


def models_for(adata, data, gene, transcript_data, *, all_measured=False):
    """Match exact IDs and check the whole measured gene before selecting tracks."""
    if transcript_data is None:
        if MODELS not in adata.varm:
            return {}
        transcript_data = get.transcripts(adata, gene=gene)
    elif not isinstance(transcript_data, TranscriptData):
        raise TypeError("Pass a TranscriptData from al.io.read_gtf() as transcript_data.")

    loci = set()
    genes = set()
    models = {}
    for tid in data.measured.intersection(transcript_data.transcript_ids):
        info = transcript_data.get_transcript_info(tid)
        for key in ("gene_symbol", "gene_id"):
            if key not in adata.var or not info[key]:
                continue
            observed = adata.var.at[tid, key]
            if pd.notna(observed) and observed not in ("", info[key]):
                raise ValueError(f"Conflicting {key} for transcript {tid!r}.")
        if info["gene_id"]:
            genes.add(info["gene_id"])
        loci.add((info["chromosome"], info["strand"]))
        if all_measured or tid in data.ids:
            models[tid] = transcript_data.arrays(tid)
    if len(genes) > 1 or len(loci) > 1:
        raise ValueError(f"Multiple loci for {gene!r}. Select a single gene ID.")
    return models


def _scale(models, *, intron_scale=0.08, padding=0):
    """Compress only sequence that is intronic in every displayed model."""
    exons = np.concatenate([model["exons"] for model in models.values()])
    boundaries = exons.ravel()
    if padding:
        boundaries = np.r_[boundaries, max(0, exons.min() - padding), exons.max() + padding]
    ends, inverse = np.unique(boundaries, return_inverse=True)
    starts, stops = inverse[: exons.size].reshape(-1, 2).T
    depth = np.bincount(starts, minlength=len(ends)) - np.bincount(stops, minlength=len(ends))
    steps = np.diff(ends) * np.where(depth.cumsum()[:-1] > 0, 1, intron_scale)
    x = np.r_[0, steps.cumsum()]
    return ends, x / x[-1]


def draw_tracks(ax, gene, ids, models, colors):
    """Align the exon midlines with the centres of the quantitative rows."""
    n = len(ids)
    ax.set(xlim=(0, 1), ylim=(n - 0.5, -0.5))
    ax.set_axis_off()
    ax.set_title(str(gene), fontstyle="italic", fontsize=14, pad=41)
    if models:
        ends, x = _scale(models)
        model = next(iter(models.values()))
        forward = model["strand"] == 1
        chrom = model["chrom"]
        if chrom.isdecimal() or chrom in {"X", "Y", "M", "MT"}:
            chrom = f"chr{chrom}"
        span = f"{chrom} · {(ends[-1] - ends[0]) / 1000:.1f} kb"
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

    for i, (tid, color) in enumerate(zip(ids, colors, strict=True)):
        if tid not in models:
            ax.text(0.5, i, tid, color=color, va="center", ha="center")
            if models:
                ax.text(
                    0.5, i + 0.21, "No GTF match", color=MUTED, fontsize=8, va="center", ha="center"
                )
            continue
        model = models[tid]
        draw_model(ax, model, color, (ends, x), i)
        length = np.diff(model["exons"], axis=1).sum()
        ax.text(0, i + 0.43, f"{length / 1000:.2f} kb", color=MUTED, va="center", fontsize=8)
        ax.text(1, i + 0.43, tid, ha="right", va="center", fontsize=8.5)


def draw_model(ax, model, color, scale, i=0):
    """Draw a full-colour structure on one common compressed genomic scale."""
    ends, x = scale
    forward = model["strand"] == 1
    left, right = np.interp(model["span"], ends, x)
    ax.plot([left, right], [i, i], color=MUTED, lw=1.1)
    for feature, height in (("exons", 0.24 if model["cds"].size else 0.34), ("cds", 0.41)):
        for a, b in np.interp(model[feature], ends, x):
            ax.add_patch(
                Rectangle(
                    (a, i - height / 2),
                    b - a,
                    height,
                    facecolor=color,
                    edgecolor=INK,
                    linewidth=0.55,
                    zorder=3,
                    clip_on=False,
                )
            )
    start, stop = (left, right) if forward else (right, left)
    ax.annotate(
        "",
        (stop, i + 0.28),
        (start, i + 0.28),
        arrowprops=dict(arrowstyle="->", color=MUTED, lw=0.9, shrinkA=0, shrinkB=0),
    )
