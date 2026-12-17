"""Concordance of signed pooled transcript shifts in two result tables."""

from textwrap import fill

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

from .._switch_results import prepare
from ._style import BLUE, MUTED, OTHER, QC_STYLE, TEAL, clean_axis
from ._volcano import _Labels


def matched(first, second, *, pair, fdr, min_delta):
    """Match complete measured panels, then keep one jointly tested transcript per gene.

    Suffixes _1 and _2 identify the input tables. Both shifts use pair[0] minus pair[1].
    The largest absolute pooled ΔPSI in either table wins, with ties broken by ID.
    The excluded count is the number of unrepresented genes in the pair's union.
    """
    if not isinstance(pair, (tuple, list)) or len(pair) != 2 or pair[0] == pair[1]:
        raise ValueError("pair must specify two distinct groups in order.")
    tables = []
    for frame in (first, second):
        _, tx, _ = prepare(frame, fdr=fdr, min_delta=min_delta, effect="pooled", detail=True)
        tx = tx[tx.group_1.eq(pair[0]) & tx.group_2.eq(pair[1])]
        if tx.empty:
            raise ValueError(f"Both results must contain the ordered pair {tuple(pair)!r}.")
        tables.append(tx)
    if first.method.iloc[0] != second.method.iloc[0]:
        raise ValueError("Compare results from the same SwitchSearch method.")
    genes = ["gene_symbol"]
    if ("gene_id" in first) != ("gene_id" in second):
        raise ValueError("Both inputs must use the same gene_id convention.")
    if "gene_id" in first:
        genes.append("gene_id")
    keys = [*genes, "group_1", "group_2", "transcript_id"]
    fields = [*keys, "tested", "delta_psi", "p_value_adj", "hit", "leader"]
    left, right = (tx[fields] for tx in tables)
    # A missing transcript changes the denominator, even when excluded from the test.
    merged = left.merge(
        right, how="outer", on=keys, suffixes=("_1", "_2"), indicator=True, validate="one_to_one"
    )
    merged["common"] = merged._merge.eq("both")
    grouped = merged.groupby(genes, observed=True, dropna=False)
    keep = grouped.common.transform("all") & merged.tested_1.eq(True) & merged.tested_2.eq(True)
    rows = merged.loc[keep].drop(columns=["common", "_merge", "tested_1", "tested_2"])
    if rows.empty:
        raise ValueError("No jointly tested transcripts with matching measured panels.")
    for name in ("hit_1", "hit_2", "leader_1", "leader_2"):
        rows[name] = rows[name].astype(bool)
    rows["magnitude"] = np.maximum(rows.delta_psi_1.abs(), rows.delta_psi_2.abs()).round(14)
    rows = rows.sort_values(["magnitude", "transcript_id"], ascending=[False, True])
    rows = rows.drop_duplicates(genes).drop(columns="magnitude").reset_index(drop=True)
    rows.attrs["excluded"] = grouped.ngroups - len(rows)
    return rows


def render(first, second, *, pair, labels, top_n, fdr, min_delta, figsize):
    """Compare one signed shift per gene and label the largest shifts shared by both screens."""
    if (
        not isinstance(labels, (tuple, list))
        or len(labels) != 2
        or not all(isinstance(s, str) and s.strip() for s in labels)
        or labels[0] == labels[1]
    ):
        raise ValueError("labels must give two distinct names for the results.")
    rows = matched(first, second, pair=pair, fdr=fdr, min_delta=min_delta)
    points = 100 * rows[["delta_psi_1", "delta_psi_2"]].to_numpy(float)
    limit = max(10, np.abs(points).max() * 1.15)
    ticks = MaxNLocator(nbins=6, symmetric=True).tick_values(-limit, limit)
    hits = rows.hit_1.astype(int) + rows.hit_2.astype(int)
    width, height = figsize or (4.9, 5.35)
    title = fill(" − ".join(map(str, pair)), max(10, int((width - 1) * 10)))
    with mpl.rc_context(QC_STYLE):
        fig, ax = plt.subplots(figsize=(width, height), layout="constrained")
        clean_axis(ax, grid="both")
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        ax.set(xlim=(-limit, limit), ylim=(-limit, limit), aspect="equal")
        ax.axhline(0, color=MUTED, lw=0.75)
        ax.axvline(0, color=MUTED, lw=0.75)
        ax.plot([-limit, limit], [-limit, limit], color=MUTED, lw=0.8, ls=(0, (4, 3)))
        for n, label, color, marker, size in [
            (0, "Neither", OTHER, "o", 24),
            (1, "One", BLUE, "o", 36),
            (2, "Both", TEAL, "D", 40),
        ]:
            subset = points[hits.eq(n)]
            ax.scatter(
                *subset.T,
                s=size,
                marker=marker,
                c=color,
                edgecolors="white",
                lw=0.55,
                label=f"{label}  {len(subset):,}",
                rasterized=len(subset) > 2000,
                zorder=3,
            )
        if top_n:
            score = np.abs(points).min(axis=1)
            best = rows.assign(score=score)[hits.eq(2)].nlargest(top_n, "score")
            ax.add_artist(_Labels(ax, points, best.gene_symbol.items()))
        ax.set_title(title, loc="left", pad=16, parse_math=False)
        ax.text(
            0,
            1.005,
            f"{len(rows):,} matched {'gene' if len(rows) == 1 else 'genes'}   ·   {rows.attrs['excluded']:,} excluded",
            transform=ax.transAxes,
            va="bottom",
            color=MUTED,
            fontsize=8,
        )
        for setter, name in zip((ax.set_xlabel, ax.set_ylabel), labels, strict=True):
            setter(
                fill(f"{name}   ·   pooled ΔPSI (pp)", max(20, int(min(width, height) * 11))),
                parse_math=False,
            )
        fig.legend(
            loc="outside lower center",
            ncols=3,
            frameon=False,
            handletextpad=0.1,
            columnspacing=1.1,
            fontsize=8,
            title=f"Gene hits   ·   q ≤ {fdr:g} and pooled Δπ ≥ {100 * min_delta:g} pp",
            title_fontsize=8,
        )
    return fig
