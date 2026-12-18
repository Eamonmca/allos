"""Typography, colours and label conventions for all Allos figures."""

from collections.abc import Mapping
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


def _span(labels, size):
    """Measure proportional text in inches, including long novel IDs."""
    from matplotlib.font_manager import FontProperties
    from matplotlib.textpath import TextToPath

    font = FontProperties(size=size)
    measure = TextToPath().get_text_width_height_descent
    return max(measure(t, font, ismath=False)[0] for t in labels) / 72


def group_colors(adata, groupby, groups, palette=None, *, axis="obs"):
    """Follow stored category colours, or the Allos group palette in display order."""
    if palette is not None:
        from matplotlib.colors import is_color_like

        if isinstance(palette, Mapping):
            if any(k not in palette for k in groups):
                raise ValueError("palette must provide a colour for every group.")
            palette = [palette[k] for k in groups]
        if (
            isinstance(palette, str)
            or len(palette) != len(groups)
            or not all(is_color_like(c) for c in palette)
        ):
            raise ValueError("Provide one valid palette colour per group.")
        return list(palette)
    if groupby is not None:
        palette = adata.uns.get(f"{groupby}_colors")
        categories = getattr(getattr(adata, axis)[groupby].dtype, "categories", None)
        if palette is not None and categories is not None and len(palette) == len(categories):
            return [palette[categories.get_loc(name)] for name in groups]
    return list(islice(cycle(GROUP_COLORS), len(groups)))


def display(fig, show, axes):
    """Preserve the Figure contract unless the caller requests Scanpy-style output."""
    if show is None:
        return fig
    if show is False:
        return axes[0] if len(axes) == 1 else axes
    if show is not True:
        raise TypeError("show must be True, False or None.")
    import matplotlib.pyplot as plt

    plt.show()


def contrast(rgba):
    return "white" if np.dot(rgba[:3], [0.299, 0.587, 0.114]) < 0.54 else "#17171b"


# QC uses blue for abundance, teal for retention and warm marks for excluded data.
BLUE = "#2375a2"
TEAL = "#148477"
EXCLUDE = "#c04e36"
GRID = "#e3eaee"
QC_STYLE = {
    **STYLE,
    "axes.titlesize": 10,
    "axes.titleweight": "bold",
    "axes.titlepad": 10,
    "axes.grid": False,
    "axes.facecolor": "white",
    "figure.facecolor": "white",
    "figure.constrained_layout.w_pad": 0.13,
    "figure.constrained_layout.h_pad": 0.12,
    "figure.constrained_layout.wspace": 0.055,
    "figure.constrained_layout.hspace": 0.07,
}


def observation_unit(adata):
    """Distinguish array spots from individual cells with imaging coordinates."""
    unit = adata.uns.get("allos", {}).get("observation_unit")
    if unit in ("Cells", "Spots", "Samples"):
        return unit
    if {"array_row", "array_col"} <= set(adata.obs):
        return "Spots"
    return "Observations" if "spatial" in adata.obsm else "Cells"


def heading(ax, title, stat=None):
    ax.set_title(title, loc="left")
    if stat:
        ax.set_title(stat, loc="right", fontsize=8.5, color=MUTED, fontweight="normal")


def mark_median(ax, median):
    """Keep the median legible over both filled and empty histogram bins."""
    from matplotlib import patheffects as pe

    line = ax.axvline(median, color=INK, ls=(0, (3, 2)), lw=1.35, clip_on=False)
    line.set_path_effects([pe.withStroke(linewidth=2.9, foreground="white")])


def clean_axis(ax, *, grid="y"):
    """Use a light scale and leave the drawing area open."""
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, colors=MUTED, labelsize=8, pad=5)
    if grid:
        ax.grid(axis=grid, color=GRID, linewidth=0.6)


def scatter_density(ax, x, y):
    """Use vector points for small samples and bounded hexagonal bins for large ones."""
    from matplotlib.colors import LinearSegmentedColormap, LogNorm

    if len(x) > 1000 and np.ptp(x) and np.ptp(y):
        cmap = LinearSegmentedColormap.from_list("counts", ["#a5cfde", BLUE, "#10324d"])
        return ax.hexbin(x, y, gridsize=55, mincnt=1, cmap=cmap, norm=LogNorm(), linewidths=0.15)
    ax.scatter(x, y, s=25, color=BLUE, edgecolors="white", linewidths=0.55, alpha=0.85)
    return None


def density_scale(fig, axes, meshes, label):
    """Use one log density scale and keep the colour strip editable in SVG."""
    vmax = max(2, *(int(mesh.get_array().max()) for mesh in meshes))
    for mesh in meshes:
        mesh.set_clim(1, vmax)
    bar = fig.colorbar(meshes[0], ax=axes, fraction=0.035, pad=0.026, shrink=0.82, aspect=32)
    bar.solids.set_rasterized(False)
    ticks = np.unique(np.geomspace(1, vmax, 5).round().astype(int))
    bar.set_ticks(ticks, labels=[f"{t:,}" for t in ticks])
    bar.minorticks_off()
    bar.ax.tick_params(length=0, colors=MUTED, labelsize=8, pad=4)
    bar.set_label(f"{label} per bin", fontsize=8.5)
    bar.outline.set_visible(False)


def figure_style(font=None, *, font_dir=None):
    """Return a Matplotlib context for editable SVG and embedded TrueType PDF text.

    Use ``with al.pl.figure_style("Arial"):`` around both plotting and saving.
    An explicit family must be installed or available in font_dir. If omitted,
    prefer Arial, then Liberation Sans, then DejaVu Sans. Local font registration
    lasts for the Python session. Plot preferences are restored on context exit.
    """
    from pathlib import Path

    import matplotlib as mpl
    from matplotlib import font_manager as fm

    if font_dir is not None:
        directory = Path(font_dir).expanduser()
        if not directory.is_dir():
            raise ValueError(f"font_dir is not a directory: {directory}")
        known = {Path(f.fname).resolve() for f in fm.fontManager.ttflist}
        for path in directory.iterdir():
            if path.suffix.lower() in {".ttf", ".otf"} and path.resolve() not in known:
                fm.fontManager.addfont(path)
    families = {face.name.casefold(): face.name for face in fm.fontManager.ttflist}
    if font is None:
        font = next(
            f for f in ("Arial", "Liberation Sans", "DejaVu Sans") if f.casefold() in families
        )
    if not isinstance(font, str) or font.casefold() not in families:
        raise ValueError(f"Font {font!r} is unavailable. Install it or pass font_dir.")
    family = families[font.casefold()]
    return mpl.rc_context(
        {
            "font.family": [family],
            "font.sans-serif": [family],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "pdf.use14corefonts": False,
            "mathtext.fontset": "custom",
            "mathtext.fallback": None,
            **{
                f"mathtext.{key}": family + suffix
                for key, suffix in {
                    "rm": "",
                    "sf": "",
                    "tt": "",
                    "cal": "",
                    "it": ":italic",
                    "bf": ":bold",
                    "bfit": ":italic:bold",
                }.items()
            },
        }
    )
