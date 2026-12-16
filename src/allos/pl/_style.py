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
