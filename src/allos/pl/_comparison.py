"""Agreement between pooled gene counts, with no assumption of matched cells."""

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

from .._comparison import compare_gene_counts
from ._style import INK, ISOFORM_COLORS, MUTED, STYLE, clean_axis, density_scale, scatter_density


def render(adata, other, *, labels=("A", "B"), layer="counts", other_layer="counts", figsize=None):
    """Show positive-in-either genes only. Both panels use the same set."""
    if (
        not isinstance(labels, (tuple, list))
        or len(labels) != 2
        or not all(isinstance(s, str) and s.strip() for s in labels)
        or labels[0] == labels[1]
    ):
        raise ValueError("Provide two distinct, nonempty labels.")
    frame = compare_gene_counts(adata, other, layer=layer, other_layer=other_layer)
    nz = frame.loc[frame["log_mean"] > 0]
    x, y = np.log1p(nz[["counts_a", "counts_b"]].to_numpy().T)
    mean, diff = nz[["log_mean", "log_difference"]].to_numpy().T
    r = "NA"
    if len(x) and np.ptp(x) and np.ptp(y):
        r = f"{np.corrcoef(x, y)[0, 1]:.3f}"

    with mpl.rc_context(STYLE):
        fig, (left, right) = plt.subplots(1, 2, figsize=figsize or (9.5, 4.1), layout="constrained")
        top = max(x.max(initial=0), y.max(initial=0)) or 1
        left.plot([0, top], [0, top], ls="--", color=MUTED, lw=1, zorder=0)
        left.set_title(
            f"{len(nz):,} of {len(frame):,} genes   ·   Pearson r = {r}",
            loc="left",
            fontsize=9,
            pad=10,
        )
        unit = "log(1 + pooled counts)"
        separator = "  ·  " if sum(map(len, labels)) <= 16 else "\n"
        left.set(xlabel=f"{labels[0]}{separator}{unit}", ylabel=f"{labels[1]}{separator}{unit}")
        right.set(xlabel=f"Mean {unit}", ylabel=f"{labels[1]} − {labels[0]}{separator}{unit}")
        title = "No detected genes"
        if len(diff):
            bias = diff.mean()
            right.axhline(bias, lw=1.3, color=INK)
            title = f"Mean {bias:+.2f}"
            if len(diff) > 1:
                margin = 1.96 * diff.std(ddof=1)
                title += f"   ·   ±1.96 SD [{bias - margin:+.2f}, {bias + margin:+.2f}]"
                if margin:
                    for limit in (bias - margin, bias + margin):
                        right.axhline(limit, lw=1.1, ls="--", color=ISOFORM_COLORS[5])
        right.set_title(title, fontsize=9, loc="left", pad=10)
        meshes = []
        for ax, u, v in ((left, x, y), (right, mean, diff)):
            clean_axis(ax, grid="both")
            mesh = scatter_density(ax, u, v)
            if mesh is not None:
                meshes.append(mesh)
        if meshes:
            density_scale(fig, [left, right], meshes, "Genes")
    return fig
