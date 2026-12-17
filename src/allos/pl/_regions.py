"""Categorical observation maps with consistent colours across sections."""

from collections.abc import Mapping
from math import ceil

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from .._coordinates import coordinates
from .._density import _positive
from ._style import GROUP_COLORS, INK, STYLE, _span, display, group_colors, observation_unit


def _levels(adata, key):
    if key not in adata.obs:
        raise ValueError(f"Unknown obs column {key!r}.")
    labels = adata.obs[key]
    if labels.isna().any():
        raise ValueError(f"Choose a label for missing values in obs[{key!r}].")
    if isinstance(labels.dtype, pd.CategoricalDtype):
        return labels.cat.remove_unused_categories().cat.categories.tolist()
    return labels.unique().tolist()


def group_embedding(
    adata,
    groupby,
    *,
    basis="umap",
    splitby=None,
    palette=None,
    labels=None,
    size=None,
    legend_loc="right margin",
    figsize=None,
    ax=None,
    show=None,
):
    """Colour observations by category in a UMAP, tissue section or other embedding.

    Parameters
    ----------
    adata
        AnnData with observation labels and two-dimensional coordinates.
    groupby
        Column in obs containing the groups to colour. A categorical column
        defines their order. Otherwise use the order of appearance.
    basis
        Key in obsm, optionally omitting the X_ prefix. Spatial image
        coordinates use a downward y axis.
    splitby
        Optional obs column for separate panels sharing one colour key.
        Each panel uses its own coordinate extent. Missing group or panel
        labels must be filled explicitly before plotting.
    palette
        Colour mapping keyed by group, or colours in observed group order.
        By default use stored group colours when available.
    labels
        Optional mapping from groups to display names. Other groups keep
        their original names.
    size
        Marker area in points squared. Defaults to a size based on panel area
        and observation count.
    legend_loc
        "right margin", "bottom", "on data" or None. On-data labels use
        group medians on each axis in the displayed panel.
    figsize
        Figure width and height in inches.
    ax
        Optional Matplotlib axis for one unsplit panel. Omit figsize.
    show
        Return the figure by default, draw it with True, or return the
        axis or list of axes with False.

    Examples
    --------
    >>> import allos as al
    >>> spots = al.datasets.mouse_spatial()
    >>> fig = al.pl.group_embedding(spots, "region", basis="spatial")
    """
    if show is not None and type(show) is not bool:
        raise TypeError("show must be True, False or None.")
    if legend_loc not in ("right margin", "bottom", "on data", None):
        raise ValueError("Choose legend_loc='right margin', 'bottom', 'on data' or None.")
    if ax is not None and (splitby is not None or figsize is not None):
        raise ValueError("Pass ax with one panel and omit splitby and figsize.")
    if size is not None:
        size = _positive(size, "size")
    xy = coordinates(adata, basis)
    groups = _levels(adata, groupby)
    if labels is not None and not isinstance(labels, Mapping):
        raise TypeError("labels must map groups to their display names.")
    names = [str(g if labels is None else labels.get(g, g)) for g in groups]
    if len(set(names)) != len(names) or not all(n.strip() for n in names):
        raise ValueError("Group display names must be distinct and nonempty.")
    panels = _levels(adata, splitby) if splitby is not None else [None]
    codes = pd.Index(groups).get_indexer(adata.obs[groupby])
    # More than eight regions need distinguishable colours without palette cycling.
    if palette is None and f"{groupby}_colors" not in adata.uns and len(groups) > len(GROUP_COLORS):
        n = len(groups)
        palette = (
            mpl.colormaps["tab20"].colors[:n]
            if n <= 20
            else mpl.colormaps["turbo"](np.linspace(0, 1, n))
        )
    colors = group_colors(adata, groupby, groups, palette)
    rgba = mpl.colors.to_rgba_array(colors)
    spatial = basis.removeprefix("X_") == "spatial"
    unit = observation_unit(adata).lower()
    n = len(panels)
    colw = _span(names, 9) + 0.49
    top = 0.39 if splitby is not None else 0.12
    right = colw if legend_loc == "right margin" else 0
    width, height = figsize or (
        max(3.45 * n + right, colw + 0.1) if legend_loc == "bottom" else 3.45 * n + right,
        3.55,
    )
    cols = max(1, min(len(groups), int(width / colw))) if legend_loc == "bottom" else 1
    rows = ceil(len(groups) / cols)
    bottom = 0.21 * rows + 0.17 if legend_loc == "bottom" else 0.11
    if figsize is None and ax is None:
        height = max(3.35 + top + bottom, rows * 0.21 + 0.21 if right else 0)
    if ax is None and (
        width - right < n * 1.1
        or height - top - bottom < 1
        or (right and rows * 0.21 > height)
        or (legend_loc == "bottom" and colw > width)
    ):
        raise ValueError("Increase figsize to leave room for the maps and legend.")
    with mpl.rc_context(STYLE):
        if ax is None:
            fig, arr = plt.subplots(1, n, figsize=(width, height), layout="none", squeeze=False)
            fig.subplots_adjust(
                left=0.1 / width,
                right=1 - (right + 0.1) / width,
                bottom=bottom / height,
                top=1 - top / height,
                wspace=0.04,
            )
            axes = arr[0].tolist()
        else:
            fig, axes = ax.figure, [ax]
        for target, section in zip(axes, panels, strict=True):
            use = (
                np.ones(len(xy), dtype=bool)
                if splitby is None
                else adata.obs[splitby].eq(section).to_numpy(dtype=bool)
            )
            points, keys = xy[use], codes[use]
            short = min(target.get_window_extent().size) / fig.dpi * 72
            area = size or min(45, (0.65 if spatial else 0.36) * short**2 / len(points))
            target.scatter(*points.T, c=rgba[keys], s=area, linewidths=0)
            target.set_aspect("equal", adjustable="box")
            target.margins(0.035)
            target.yaxis.set_inverted(spatial)
            target.set_axis_off()
            if section is not None:
                target.set_title(
                    f"{section}  ·  {len(points):,} {unit}", fontsize=10.6, weight="bold", pad=6
                )
            if legend_loc == "on data":
                for i in np.unique(keys):
                    center = np.median(points[keys == i], axis=0)
                    target.text(
                        *center,
                        names[i],
                        ha="center",
                        va="center",
                        fontsize=9.5,
                        weight="bold",
                        color=INK,
                        bbox=dict(fc="white", ec="none", alpha=0.85, pad=0.5),
                    )
        if legend_loc in ("right margin", "bottom"):
            handles = [
                Line2D([], [], marker="o", mec="none", ms=7.6, ls="none", color=c) for c in colors
            ]
            owner = fig if ax is None else ax
            if legend_loc == "bottom":
                loc = "center" if ax is None else "upper center"
                anchor = (0.5, bottom / height * 0.48 if ax is None else -0.02)
            else:
                loc = "center left"
                anchor = (1 - right / width if ax is None else 1.02, 0.5)
            owner.legend(
                handles,
                names,
                frameon=False,
                loc=loc,
                bbox_to_anchor=anchor,
                ncols=cols,
                fontsize=9,
                handletextpad=0.45,
                columnspacing=1.1,
                labelspacing=0.48,
                borderaxespad=0,
                handlelength=0.9,
                borderpad=0,
            )
        return display(fig, show, axes)
