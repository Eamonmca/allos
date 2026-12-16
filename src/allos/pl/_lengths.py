"""Spliced lengths of detected transcript models, measured in kilobases."""

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator, PercentFormatter

from .. import _genes, _qc
from ..transcript_data import MODELS, TranscriptData
from ._style import INK, ISOFORM_COLORS, MUTED, STYLE, clean_axis


def _lengths(adata, layer, min_counts, transcript_data=None):
    counts = _qc.transcript_totals(adata, layer, min_counts)
    if transcript_data is None:
        lengths, _ = _qc.annotations(adata)
        reference = lengths.dropna()
    else:
        if not isinstance(transcript_data, TranscriptData):
            raise TypeError("Pass a TranscriptData from al.io.read_gtf() as transcript_data.")
        _genes.gene_map(adata)
        if MODELS in adata.varm and transcript_data.gtf_sha256 != adata.uns["allos"]["gtf_sha256"]:
            raise ValueError("The reference GTF differs from the attached annotation.")
        table = transcript_data.transcript_lengths_table().set_index("transcript_id")
        symbols = table["gene"].reindex(adata.var_names).fillna("")
        if (symbols.ne("") & symbols.ne(adata.var["gene_symbol"])).any():
            raise ValueError("Conflicting gene_symbol in the supplied GTF.")
        reference = table["length"]
        lengths = reference.reindex(adata.var_names)
    detected = counts > 0
    use = detected & lengths.notna().to_numpy()
    label = f"{use.sum():,} / {detected.sum():,} detected transcripts matched"
    return reference.to_numpy() / 1000, lengths.to_numpy()[use] / 1000, counts[use], label


def _edges(kb, limit):
    """Use equal-width bins on the plotted scale, including the longest model."""
    lo, hi = kb.min(), kb.max()
    if lo == hi:
        return np.linspace(0.8 * lo, 1.2 * hi, 6), False
    n = min(limit, max(8, int(np.sqrt(len(kb)) * 2)))
    if hi / lo > 50:
        return np.geomspace(lo, hi, n + 1), True
    pad = (hi - lo) / (2 * n)
    return np.linspace(max(0, lo - pad), hi + pad, n + 1), False


def _axis(ax, edges, log):
    clean_axis(ax)
    ax.set_xlabel("Spliced length (kb)")
    if log:
        ax.set_xscale("log")
        ax.xaxis.set_major_formatter("{x:g}")
    else:
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.set_xlim(edges[0], edges[-1])
    ax.set_ylim(bottom=0)


def _median(kb, weights):
    """Take the central one or two observations without expanding integer counts."""
    order = kb.argsort()
    cumulative = weights[order].cumsum()
    n = cumulative[-1]
    ranks = [(n - 1) // 2, n // 2]
    return kb[order[np.searchsorted(cumulative, ranks, side="right")]].mean()


def distribution(adata, *, layer="counts", min_counts=1, weight_by_counts=False, figsize=None):
    if not isinstance(weight_by_counts, (bool, np.bool_)):
        raise TypeError("weight_by_counts must be True or False.")
    _, kb, counts, label = _lengths(adata, layer, min_counts)
    with mpl.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=figsize or (6.4, 3.25), layout="constrained")
        ax.set_title(label, loc="left", fontsize=9, color=MUTED, pad=10)
        if not len(kb):
            ax.set_axis_off()
            ax.text(0.5, 0.5, "No detected models", ha="center", color=MUTED)
            return fig
        weights = counts if weight_by_counts else np.ones(len(kb), dtype=np.int64)
        median = _median(kb, weights)
        edges, log = _edges(kb, 50)
        ax.hist(
            kb,
            edges,
            weights=100.0 * weights / weights.sum(),
            color=ISOFORM_COLORS[0],
            edgecolor="white",
            linewidth=0.6,
        )
        ax.axvline(median, color=INK, ls="--", lw=1.2, clip_on=False)
        ax.set_title(f"Median {median:.3g} kb", loc="right", fontsize=9, pad=10)
        ax.set_ylabel("Assigned counts" if weight_by_counts else "Transcripts")
        ax.yaxis.set_major_formatter(
            PercentFormatter(100, decimals=1 if ax.get_ylim()[1] < 5 else 0)
        )
        _axis(ax, edges, log)
    return fig


def bias(adata, *, layer="counts", min_counts=1, transcript_data=None, figsize=None):
    ref, kb, _, label = _lengths(adata, layer, min_counts, transcript_data)
    universe = "Reference GTF" if transcript_data is not None else "Measured models"
    with mpl.rc_context(STYLE):
        if not len(kb):
            fig, ax = plt.subplots(figsize=figsize or (6.4, 1.8), layout="constrained")
            ax.set_axis_off()
            ax.text(0.5, 0.5, f"No detected models\n{label}", ha="center", color=MUTED)
            return fig
        fig, (hist, ratio, cdf) = plt.subplots(
            1, 3, figsize=figsize or (9.8, 3.25), layout="constrained"
        )
        edges, log = _edges(ref, 18)
        labels = [f"{universe} ({len(ref):,})", label]
        pct, _, _ = hist.hist(
            [ref, kb],
            edges,
            weights=[np.full(len(v), 100 / len(v)) for v in (ref, kb)],
            color=[MUTED, ISOFORM_COLORS[0]],
            label=labels,
            rwidth=0.9,
        )
        hist.set_ylabel("Transcripts")
        hist.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
        ratio.axhline(1, c=MUTED, lw=0.9, ls="--")
        valid = pct[0] > 0
        center = np.sqrt(edges[1:] * edges[:-1]) if log else (edges[1:] + edges[:-1]) / 2
        ratio.scatter(
            center[valid],
            pct[1, valid] / pct[0, valid],
            s=23,
            color=ISOFORM_COLORS[0],
            zorder=3,
            clip_on=False,
        )
        ratio.set_ylabel("Detected / reference share")
        ratio.yaxis.set_major_formatter("{x:g}×")
        for values, colour, lw in [(ref, MUTED, 2.8), (kb, ISOFORM_COLORS[0], 1.4)]:
            x, n = np.unique(values, return_counts=True)
            cdf.step(
                np.r_[edges[0], x, edges[-1]],
                np.r_[0, n.cumsum() / len(values), 1],
                where="post",
                color=colour,
                lw=lw,
            )
        cdf.set_ylabel("Cumulative share")
        cdf.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        for ax in (hist, ratio, cdf):
            _axis(ax, edges, log)
        fig.legend(loc="outside upper center", ncols=2, frameon=False, handlelength=1.3)
    return fig
