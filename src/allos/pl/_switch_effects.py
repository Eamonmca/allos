"""One ordered contrast, with transcript fractions beside the gene-level test."""

from textwrap import fill

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

from ._style import BLUE, GRID, INK, MUTED, QC_STYLE, TEAL, _span, clean_axis


def render(rows, pair, *, figsize):
    """Show the two PSI endpoints, the signed change in points and the gene q-value."""
    symbols = [fill(str(g), 26, break_on_hyphens=False) for g in rows.gene_symbol]
    ids = [fill(str(t), 38, break_on_hyphens=False) for t in rows.transcript_id]
    groups = [fill(str(g), 43, break_on_hyphens=False) for g in pair]

    def span(labels, size):
        return _span((line for label in labels for line in label.split("\n")), size)

    with mpl.rc_context(QC_STYLE):
        left = max(1.3, span(ids, 7.6), 1.2 * span(symbols, 9.5)) + 0.6
        right = 2.0
        row_h = 0.43 + 0.15 * max(
            x.count("\n") + y.count("\n") for x, y in zip(symbols, ids, strict=True)
        )
        top = 0.62 + 0.165 * max(s.count("\n") for s in groups)
        width = max(left + 3.75 + right, sum(span([g], 9) for g in groups) + 1.1)
        height = top + row_h * len(rows) + 0.39
        fig, ax = plt.subplots(figsize=figsize or (width, height), layout="none")
        # Keep text, markers and margins in proportion on a compact custom canvas.
        w, h = fig.get_size_inches()
        scale = min(1, w / width, h / height)
        width, height = w / scale, h / scale
        fig.subplots_adjust(
            left=left / width, right=1 - right / width, top=1 - top / height, bottom=0.39 / height
        )
        clean_axis(ax, grid="x")
        ax.tick_params(labelsize=8 * scale, pad=5 * scale)
        ax.set_xlim(0, 1)
        ax.set_ylim(len(rows) - 0.5, -0.5)
        ax.xaxis.tick_top()
        ticks = np.linspace(0, 1, 5)
        ax.set_xticks(ticks, [f"{v:.0%}" for v in ticks])
        ax.set_yticks([])
        x = -(left - 0.28) * 72
        transform = ax.get_yaxis_transform()

        def label(y, text, dx, dy=0, size=9, color=INK, *, left=False, **kwargs):
            ax.annotate(
                text,
                (0 if left else 1, y),
                xycoords=transform,
                xytext=(dx * scale, dy * scale),
                textcoords="offset points",
                ha="left" if left else "right",
                va="center",
                fontsize=size * scale,
                color=color,
                parse_math=False,
                **kwargs,
            )

        label(-0.5, "Gene / transcript", x, 9, 8, MUTED, left=True)
        label(-0.5, "ΔPSI (pp)", 64, 9, 8, MUTED)
        label(-0.5, "Gene q", 132, 9, 8, MUTED)
        # Separate nearly coincident endpoints vertically, preserving their x coordinates.
        y = np.arange(len(rows))
        near = rows.delta_psi.abs() * (width - left - right) < 0.11
        offset = np.where(near, 0.06 * len(rows) / (height - top - 0.39), 0)
        ax.hlines(y, rows.psi_1, rows.psi_2, color="#a6b8c2", lw=1.6 * scale)
        dot = dict(s=56 * scale**2, lw=0.65 * scale, edgecolor="white", clip_on=False, zorder=3)
        ax.scatter(rows.psi_1, y - offset, color=BLUE, marker="o", label=groups[0], **dot)
        ax.scatter(rows.psi_2, y + offset, color=TEAL, marker="s", label=groups[1], **dot)
        fig.legend(
            loc="upper center", ncols=2, frameon=False, fontsize=9 * scale, handletextpad=0.1
        )
        for i, row in enumerate(rows.itertuples()):
            weight = "bold" if row.hit else "normal"
            dy = 5 + 4 * ids[i].count("\n")
            label(i, symbols[i], x, dy, 9.5, left=True, style="italic", weight=weight)
            label(i, ids[i], x, -5 - 5 * symbols[i].count("\n"), 7.6, MUTED, left=True)
            if row.leader:
                label(i, "◆", x - 12, 0, 7.5, left=True)
            d = 100 * row.delta_psi
            change = f"{d:+.1g}" if 0 < abs(d) < 0.05 else f"{d:+.1f}"
            change = change.replace("-", "−") if d else "0.0"
            label(i, change, 64, color=BLUE if d > 0 else TEAL if d < 0 else MUTED, weight="bold")
            q = row.p_value_adj
            label(i, f"{q:.2g}" if q else "≈0", 132, size=8.5)
        span_x = width - left - right
        x0, x1 = -(left - 0.12) / span_x, 1 + (right - 0.12) / span_x
        for i in np.arange(-0.5, len(rows)):
            ax.axhline(i, x0, x1, lw=0.6 * scale, color=GRID, clip_on=False)
        fig.text(
            0.12 / width,
            0.13 / height,
            "◆  Leading isoform changed      Bold genes pass the screen      ΔPSI = first − second",
            fontsize=8 * scale,
            color=MUTED,
        )
        return fig
