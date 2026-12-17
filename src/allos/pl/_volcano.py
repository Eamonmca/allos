"""One point per tested gene, with shared effect and significance scales."""

from math import ceil
from textwrap import fill

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.artist import Artist
from matplotlib.lines import Line2D
from matplotlib.path import Path
from matplotlib.ticker import MaxNLocator
from matplotlib.transforms import Bbox

from ._style import BLUE, MUTED, OTHER, QC_STYLE, TEAL, clean_axis


class _Labels(Artist):
    """Place editable labels in physical units after layout, including on resize."""

    def __init__(self, ax, points, labels):
        super().__init__()
        self.set_zorder(4)
        self.set_in_layout(False)
        self.points = points
        self.labels = []
        for i, label in labels:
            text = ax.annotate(
                str(label),
                points[i],
                xytext=(0, 0),
                textcoords="offset points",
                ha="center",
                va="center",
                fontsize=8,
                fontstyle="italic",
                parse_math=False,
                bbox=dict(fc="white", ec="none", alpha=0.93, pad=0.4),
                arrowprops=dict(arrowstyle="-", lw=0.55, color=MUTED, shrinkA=1, shrinkB=4),
                zorder=5,
            )
            text.set_in_layout(False)
            self.labels.append((i, text))

    def draw(self, renderer):
        unit = renderer.points_to_pixels(1)
        ax = self.axes
        width, height = ax.bbox.size / unit
        points = (ax.transData.transform(self.points) - ax.bbox.min) / unit
        used = []
        for i, text in self.labels:
            x, y = points[i]
            w, h, _ = renderer.get_text_width_height_descent(
                text.get_text(), text.get_fontproperties(), False
            )
            w, h = w / (2 * unit) + 1.6, max(h / unit, text.get_fontsize()) / 2 + 1.5
            text.set_visible(False)
            if 2 * w >= width:
                continue
            # First place the label next to its marker, then try short leader lines.
            offsets = [(0, h + 5), (w + 5, 0), (-w - 5, 0), (0, -h - 5)]
            offsets.extend(
                (side * (w + 6), level * (h + 6))
                for level in (1, -1, 2, -2, 3, -3, 4, -4)
                for side in (-1, 1, 0)
            )
            for dx, dy in offsets:
                tx, ty = np.clip(x + dx, w, width - w), y + dy
                if ty < h or ty > height - h:
                    continue
                box = Bbox.from_extents(tx - w, ty - h, tx + w, ty + h)
                line = Path([(x, y), (tx, ty)])
                if any(
                    box.overlaps(previous)
                    or line.intersects_bbox(previous, filled=False)
                    or connector.intersects_bbox(box, filled=False)
                    for previous, connector in used
                ):
                    continue
                if np.any(np.all(np.abs(points - (tx, ty)) < (w + 4, h + 4), axis=1)):
                    continue
                used.append((box, line))
                text.set_position((tx - x, ty - y))
                text.arrow_patch.set_visible((tx != x and dy != 0) or abs(dy) > h + 5.5)
                text.set_visible(True)
                break


def _panel(ax, frame, top_n, compact):
    """Draw all genes, distinguishing leader changes only among hits."""
    points = frame[["x", "y"]].to_numpy()
    hit = frame.hit.to_numpy(bool)
    leader = frame.leader.to_numpy(bool)
    cap = frame.capped.to_numpy(bool)
    for mask, color, size, marker in [
        (~hit, OTHER, 18, "o"),
        (hit & ~leader, BLUE, 28, "o"),
        (hit & leader, TEAL, 33, "D"),
    ]:
        for keep, symbol in [(mask & ~cap, marker), (mask & cap, "^")]:
            if keep.any():
                ax.scatter(
                    *points[keep].T,
                    color=color,
                    s=size * (0.68 if compact else 1) * (1.45 if symbol == "^" else 1),
                    marker=symbol,
                    linewidths=0.29 if compact else 0.45,
                    edgecolors="white",
                    alpha=0.85 if color == OTHER else 0.96,
                    rasterized=keep.sum() > 2000,
                    zorder=2,
                )
    if top_n and hit.any():
        selected = frame.iloc[np.flatnonzero(hit)]
        ranked = selected.assign(magnitude=selected.effect.abs()).sort_values(
            ["p_value_adj", "magnitude", "gene_symbol"], ascending=[True, False, True]
        )
        ax.add_artist(_Labels(ax, points, ranked.gene_symbol.head(top_n).items()))
    count = f"{hit.sum():,} {'hit' if hit.sum() == 1 else 'hits'} · {len(frame):,} tested"
    ax.text(
        0.5 if compact else 0,
        1.005,
        count,
        transform=ax.transAxes,
        va="bottom",
        ha="center" if compact else "left",
        color=MUTED,
        fontsize=9 if compact else 8,
    )


def render(
    genes, pairs, *, fdr, min_delta, top_n, ncols, signed, max_log, figsize, compact, labels
):
    """Render a grid using effects and calls computed once for the selected contrasts."""
    from collections.abc import Mapping

    if compact and len(pairs) > ncols:
        raise ValueError("A compact row requires ncols at least as large as the number of pairs.")
    if labels is not None and not isinstance(labels, Mapping):
        raise ValueError("labels must map groups to display names.")
    names = labels or {}
    threshold = -np.log10(fdr)
    if max_log is not None and (not np.isfinite(max_log) or max_log <= 0 or max_log < threshold):
        raise ValueError("max_log must be positive, finite and include the FDR threshold.")
    with np.errstate(divide="ignore"):
        score = -np.log10(genes.p_value_adj.to_numpy(float))
    top = max(2, threshold, score[np.isfinite(score)].max(initial=0))
    if np.isposinf(score).any():
        top = max_log if max_log is not None else ceil(top * 1.1)
    limit = min(top, max_log) if max_log is not None else top
    capped = score > limit
    frame = genes.assign(x=100 * genes.effect, y=np.minimum(score, limit), capped=capped)
    groups = frame.groupby(["group_1", "group_2"], observed=True, sort=False).indices
    xmax = max(20, min_delta * 100, frame.x.abs().to_numpy().max(initial=0))
    cols = min(ncols, len(pairs))
    rows = ceil(len(pairs) / cols)
    width = 4.95 if cols == 1 else 3.28 * cols + 0.55
    if compact:
        width = max(4.5, 2.35 * cols + 0.6)
    size = figsize or (width, 2.98 * rows + 0.64)
    if compact and (size[0] < max(3.55, 1.65 * cols + 0.65) or size[1] < 2.55):
        raise ValueError("Increase figsize for the compact volcano row.")
    with mpl.rc_context(QC_STYLE):
        fig, axes = plt.subplots(
            rows, cols, figsize=size, layout="constrained", squeeze=False, sharex=True, sharey=True
        )
        if compact:
            fig.set_layout_engine("none")
            w, h = size
            gap = 0.15
            aw = (w - 0.79 - gap * (cols - 1)) / cols
            for i, axis in enumerate(axes.flat):
                axis.set_position([(0.69 + i * (aw + gap)) / w, 0.64 / h, aw / w, 1 - 1.72 / h])
        else:
            fig.get_layout_engine().set(h_pad=0.075)
        for i, ax in enumerate(axes.flat):
            if i >= len(pairs):
                ax.set_visible(False)
                continue
            pair = tuple(pairs[i])
            chars = max(10, int((size[0] / cols - 0.52) * 11))
            left, right = (str(names.get(g, g)) for g in pair)
            title = f"{left} vs {right}"
            if len(title) > chars:
                title = f"{fill(left, chars)} vs\n{fill(right, chars)}"
            ax.set_title(
                title,
                fontsize=10.6 if compact else 9.4,
                loc="center" if compact else "left",
                pad=17 if compact else 15,
                weight="bold" if compact else None,
                linespacing=1.15,
                parse_math=False,
            )
            clean_axis(ax, grid="y" if pair in groups else None)
            ax.set_xlim((-1.07 if signed else -0.035) * xmax, 1.07 * xmax)
            ax.set_ylim(-0.045 * limit, 1.15 * limit)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 1.5, 2, 2.5, 5, 10]))
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
            if compact:
                ax.xaxis.set_major_locator(MaxNLocator(nbins=3, steps=[1, 2, 2.5, 5, 10]))
                ax.tick_params(labelsize=9.1, pad=4)
            if i + cols >= len(pairs):
                ax.tick_params(labelbottom=True)
            if pair not in groups:
                ax.text(
                    0.5, 0.5, "No eligible genes", ha="center", color=MUTED, transform=ax.transAxes
                )
                continue
            rule = dict(ls=(0, (3, 3)), color=MUTED, lw=0.8, zorder=1)
            ax.axhline(threshold, **rule)
            for x in {100 * min_delta, -100 * min_delta} if signed else [100 * min_delta]:
                ax.axvline(x, **rule)
            _panel(ax, frame.iloc[groups[pair]].reset_index(drop=True), top_n, compact)
        xlabel = "Signed Δπ (pp) · top ΔPSI, first − second" if signed else "Δπ (percentage points)"
        if compact:
            fig.supxlabel(
                ("Signed " if signed else "") + "Δπ (percentage points)",
                x=0.5 + 0.24 / w,
                y=0.14 / h,
                fontsize=10.3,
            )
            axes[0, 0].set_ylabel("−log$_{10}$(adjusted p)", fontsize=10.2)
        else:
            fig.supxlabel(xlabel, fontsize=9)
            fig.supylabel("−log$_{10}$(adjusted p)", fontsize=9)
        labels = [
            (OTHER, "o", "Other genes"),
            (BLUE, "o", "Hit"),
            (TEAL, "D", "Hit + leader change"),
        ]
        if capped.any():
            labels.append((MUTED, "^", f"Above {limit:g}"))
        handles = [
            Line2D([], [], marker=mark, ms=5, color=color, ls="", label=name)
            for color, mark, name in labels
        ]
        fig.legend(
            handles=handles,
            loc="upper right" if compact else "outside upper center",
            ncols=len(labels) if size[0] >= 1.3 * len(labels) else 2,
            frameon=False,
            fontsize=9 if compact else 8,
            handlelength=1 if compact else 2,
            columnspacing=1.1,
            handletextpad=0.2,
        )
    return fig
