"""Typography, colours and label conventions for all Allos figures."""

from itertools import cycle, islice

import numpy as np

INK = "#26313c"
MUTED = "#64707a"
ISOFORM_COLORS = ("#0072b2", "#e69f00", "#009e73", "#b45c91", "#56b4e9", "#d55e00", "#7268ae")


GROUP_COLORS = (
    "#68b897",
    "#298574",
    "#975995",
    "#68b9df",
    "#2776b1",
    "#f4bd63",
    "#df752f",
    "#c46b87",
)
OTHER = "#c2cbd1"


STYLE = {
    "font.size": 9,
    "axes.labelsize": 9,
    "axes.labelpad": 6,
    "text.color": INK,
    "axes.labelcolor": INK,
    "ytick.color": INK,
    "xtick.color": INK,
    "axes.titlecolor": INK,
}


def group_colors(adata, groupby, groups):
    """Follow stored category colours, or the Allos group palette in display order."""
    if groupby is not None:
        palette = adata.uns.get(f"{groupby}_colors")
        categories = getattr(adata.obs[groupby].dtype, "categories", None)
        if palette is not None and categories is not None and len(palette) == len(categories):
            return [palette[categories.get_loc(name)] for name in groups]
    return list(islice(cycle(GROUP_COLORS), len(groups)))


def contrast(rgba):
    return "white" if np.dot(rgba[:3], [0.299, 0.587, 0.114]) < 0.54 else "#17171b"


def clean_axis(ax, *, grid="y"):
    """Use a light scale and leave the drawing area open."""
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, colors=MUTED, labelsize=8, pad=5)
    if grid:
        ax.grid(axis=grid, color="#e2e8ec", linewidth=0.65)


def scatter_density(ax, x, y):
    """Use vector points for small samples and bounded hexagonal bins for large ones."""
    from matplotlib.colors import LinearSegmentedColormap, LogNorm

    if len(x) > 1000 and np.ptp(x) and np.ptp(y):
        cmap = LinearSegmentedColormap.from_list("counts", ["#8cc6df", ISOFORM_COLORS[0], INK])
        return ax.hexbin(x, y, gridsize=55, mincnt=1, cmap=cmap, norm=LogNorm())
    ax.scatter(x, y, s=14, color=ISOFORM_COLORS[0], edgecolors="none", alpha=0.75)
    return None


def density_scale(fig, axes, meshes, label):
    """Use one log density scale and keep the colour strip editable in SVG."""
    vmax = max(2, *(mesh.get_array().max() for mesh in meshes))
    for mesh in meshes:
        mesh.set_clim(1, vmax)
    bar = fig.colorbar(meshes[0], ax=axes, fraction=0.035, pad=0.02, aspect=32)
    bar.solids.set_rasterized(False)
    bar.set_label(f"{label} per bin")
    bar.outline.set_visible(False)
