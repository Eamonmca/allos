"""Annotated matrices of pairwise gene tests and group similarities."""

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from matplotlib.ticker import FixedLocator, MaxNLocator, PercentFormatter

from ._style import MUTED, QC_STYLE, _span, contrast

_TITLES = {
    "hits": "SwitchSearch hits",
    "leaders": "Hits with leader change",
    "tested": "Tested genes",
    "fraction": "Hits / tested",
    "similarity": "Spearman ρ",
}


def render(matrices, *, stat, labels, figsize):
    square = stat == "similarity"
    percent = stat == "fraction"
    data = np.concatenate([m.to_numpy().ravel() for m in matrices.values()])
    values = data[np.isfinite(data)]
    hi = 1 if square or percent else values.max(initial=1)
    lo = -1 if square else 0
    norm = mpl.colors.Normalize(lo, hi)
    cmap = mpl.colormaps["RdBu" if square else "Blues"].with_extremes(bad="#edf1f4")
    names = {g: str((labels or {}).get(g, g)) for m in matrices.values() for g in m.index}
    with mpl.rc_context(QC_STYLE):
        margin = _span(names.values(), 8.5)
        widths = [len(m) - int(not square) for m in matrices.values()]
        cell = max(0.47 if square else 0.41, min(0.77, 2.1 / max(widths)))
        width = sum(widths) * cell + len(widths) * (margin + 0.38) + 1.22
        height = max(3.0, max(widths) * cell + 0.78 * margin + 0.7)
        fig, axes = plt.subplots(
            1,
            len(matrices),
            squeeze=False,
            layout="compressed" if len(set(widths)) == 1 else "constrained",
            figsize=figsize or (width, height),
            width_ratios=widths,
        )
        for ax, (title, matrix) in zip(axes.flat, matrices.items(), strict=True):
            ticks = [names[g] for g in matrix.index]
            array = matrix.to_numpy()
            if not square:
                array = array[1:, :-1]
            n = len(array)
            rgba = cmap(norm(array))
            ax.set(xlim=(-0.5, n - 0.5), ylim=(n - 0.5, -0.5), aspect="equal")
            for i, j in np.ndindex(array.shape):
                if not square and j > i:
                    continue
                ax.add_patch(
                    Rectangle(
                        (j - 0.5, i - 0.5), 1, 1, facecolor=rgba[i, j], edgecolor="white", lw=1.35
                    )
                )
                value = array[i, j]
                valid = np.isfinite(value)
                fmt = ".2f" if square else (".0%" if percent else ",.0f")
                text = format(value, fmt).replace("-", "−") if valid else "–"
                ax.text(
                    j,
                    i,
                    text,
                    ha="center",
                    va="center",
                    fontsize=8 if len(text) < 6 else 7,
                    color=contrast(rgba[i, j]) if valid else MUTED,
                )
            ax.set_yticks(range(n), ticks[-n:], fontsize=8.5)
            ax.set_xticks(
                range(n),
                ticks[:n],
                rotation=48 if n >= 9 else 38,
                ha="right",
                rotation_mode="anchor",
                fontsize=8.5,
            )
            ax.tick_params(which="both", length=0, pad=4)
            ax.spines[:].set_visible(False)
            if title is not None:
                ax.set_title(str(title))
        bar = fig.colorbar(
            mpl.cm.ScalarMappable(norm=norm, cmap=cmap),
            ax=list(axes.flat),
            shrink=0.85,
            aspect=22,
            pad=0.045,
        )
        bar.set_label(_TITLES[stat])
        bar.outline.set_visible(False)
        bar.ax.tick_params(labelsize=8, length=2.5, color=MUTED)
        bar.locator = (
            FixedLocator(np.linspace(lo, hi, 5))
            if square or percent
            else MaxNLocator(nbins=5, integer=True)
        )
        if percent:
            bar.formatter = PercentFormatter(1)
        bar.update_ticks()
    return fig
