"""Render observation-level QC on image coordinates with Scanpy."""

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from anndata import AnnData
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, StrMethodFormatter

from .. import _qc, pp
from ._style import EXCLUDE, MUTED, QC_STYLE, heading

_DECISIONS = ("#cbd6de", EXCLUDE)


def _scanpy():
    try:
        import scanpy as sc
    except ModuleNotFoundError as e:
        if e.name != "scanpy":
            raise
        raise ImportError("Install coordinate plots with pip install 'allos[scanpy]'.") from e

    return sc


def _scale(fig, ax, points):
    bar = fig.colorbar(points, cax=ax, orientation="horizontal")
    bar.solids.set_rasterized(False)
    bar.outline.set_visible(False)
    upper = bar.vmax
    # Include the observed maximum and leave space for the label on deep libraries.
    bins = 4 if upper < 1000 else 3 if upper < 100000 else 2
    ticks = MaxNLocator(nbins=bins, integer=True, min_n_ticks=1).tick_values(0, upper)
    bar.set_ticks([*ticks[ticks < upper * (1 - 0.55 / bins)], upper])
    bar.formatter = StrMethodFormatter("{x:,.0f}")
    bar.update_ticks()
    ax.tick_params(length=0, pad=4, labelsize=8, colors=MUTED)


def render(adata, *, layer="counts", min_counts=None, min_transcripts=None, figsize=None):
    """View tissue depth, transcript detection and optional cell filter decisions."""
    sc = _scanpy()
    xy = np.asarray(adata.obsm.get("spatial"))
    if (
        not adata.n_obs
        or xy.shape != (adata.n_obs, 2)
        or xy.dtype.kind not in "iuf"
        or not np.isfinite(xy).all()
    ):
        raise ValueError(
            "Provide two finite image coordinates (x, y) per observation in obsm['spatial']."
        )

    panels = [
        (
            "total_counts",
            "Assigned counts",
            LinearSegmentedColormap.from_list(
                "counts", ["#dbeaf3", "#5daace", "#1671aa", "#103e64"]
            ),
        ),
        (
            "n_transcripts_by_counts",
            "Detected transcripts",
            LinearSegmentedColormap.from_list(
                "detected", ["#d7efe6", "#73c7b1", "#188775", "#074a48"]
            ),
        ),
    ]
    limits = [(min_counts, "counts"), (min_transcripts, "transcripts")]
    if min_counts is not None or min_transcripts is not None:
        qc = pp.filter_cells(
            adata, layer=layer, min_counts=min_counts, min_transcripts=min_transcripts, preview=True
        )
        qc["excluded"] = (~qc["keep"]).astype(int)
        panels.append(("excluded", "Filter preview", ListedColormap(_DECISIONS)))
    else:
        qc = _qc.metrics(adata, layer, observations_only=True)
    # Scanpy may categorise annotations or add a palette. Isolate that state and
    # never copy the count matrix, histology image or other uns entries.
    view = AnnData(obs=qc, obsm={"spatial": xy})
    n = len(panels)
    width, height = figsize or (n * 3.1, 3.48)
    if width / n < 2.45 or height < 2:
        raise ValueError("Increase figsize to leave room for the spatial QC panels.")
    size = min(36, (55 * min(width / n - 0.3, height - 0.8)) ** 2 / adata.n_obs)

    with mpl.rc_context(QC_STYLE):
        fig, axes = plt.subplots(1, n, figsize=(width, height), layout="none")
        fig.subplots_adjust(
            left=0.15 / width,
            right=1 - 0.15 / width,
            top=1 - 0.37 / height,
            bottom=0.53 / height,
            wspace=0.1,
        )
        for ax, (key, title, cmap) in zip(axes, panels, strict=True):
            sc.pl.embedding(
                view,
                basis="spatial",
                color=key,
                ax=ax,
                show=False,
                save=False,
                frameon=False,
                title="",
                cmap=cmap,
                colorbar_loc=None,
                sort_order=False,
                vmin=0,
                vmax=max(1, qc[key].max()),
                size=size,
                marker="o",
            )
            points = ax.collections[0]
            points.set_rasterized(False)
            ax.margins(0.03)
            ax.invert_yaxis()
            ax.set_aspect("equal", adjustable="datalim")
            heading(ax, title)
            x, _, w, _ = ax.get_position().bounds
            if key != "excluded":
                _scale(
                    fig,
                    fig.add_axes([x + 0.07 * w, 0.33 / height, 0.86 * w, 0.075 / height]),
                    points,
                )
                continue
            rules = [f"≥{x:,} {name}" for x, name in limits if x is not None]
            kept = qc["keep"].sum()
            labels = [f"Keep {kept:,}", f"Exclude {len(qc) - kept:,}"]
            markers = [
                Line2D([], [], linestyle="none", marker="o", color=c, markersize=6)
                for c in _DECISIONS
            ]
            fig.legend(
                markers,
                labels,
                frameon=False,
                fontsize=8.5,
                loc="center",
                ncols=2,
                handlelength=0.8,
                handletextpad=0.45,
                columnspacing=1.5,
                bbox_to_anchor=(x + w / 2, 0.36 / height),
            )
            fig.text(
                x + w / 2,
                0.13 / height,
                "  ·  ".join(rules),
                color=MUTED,
                fontsize=8,
                ha="center",
                va="center",
            )
    return fig
