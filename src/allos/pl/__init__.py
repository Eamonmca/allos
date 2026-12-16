"""Isoform and quality-control plots on AnnData. Matplotlib is loaded only when drawing a figure.

Each function returns a Matplotlib Figure. For isoform plots use a symbol and an obs column
for grouping. Pass groups to subset or reorder its labels. By default, show
two transcripts ranked by mean pooled usage across covered groups. Pass
top_n=None for all or transcripts for specific IDs in display order. All
measured transcripts of the gene contribute to usage, including unmodelled
ones. Models come from the AnnData or a standalone TranscriptData.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from .._usage import usage

if TYPE_CHECKING:
    from matplotlib.figure import Figure

__all__ = [
    "isoform_heatmap",
    "isoform_dotplot",
    "isoform_replicates",
    "isoform_stacked_bar",
    "isoform_violin",
    "qc_metrics",
    "isoforms_per_gene",
    "transcript_lengths",
    "transcript_biotypes",
]


def _renderer(*, qc=False):
    try:
        if qc:
            from ._quality import render
        else:
            from ._render import render
    except ModuleNotFoundError as e:
        if e.name == "matplotlib":
            raise ImportError("Install plotting support with pip install 'allos[plot]'.") from e
        raise
    return render


def _plot(
    kind,
    adata,
    gene,
    groupby,
    transcript_data,
    transcripts,
    top_n,
    groups,
    layer,
    figsize,
    **options,
):
    if groupby is None:
        raise ValueError("Isoform plots require a groupby column.")
    if kind == "replicates" and options["replicate"] in (None, groupby):
        raise ValueError("replicate requires a distinct groupby column.")
    render = _renderer()
    data = usage(
        adata, gene, groupby, transcripts=transcripts, top_n=top_n, groups=groups, layer=layer
    )
    if kind == "replicates":
        options["donors"] = data.replicates(adata, options["replicate"])
    if kind == "dotplot":
        options["sizes"] = data.prevalence(options["psi_threshold"])
    if options.pop("add_gex_band", False):
        options["gex"] = data.cp10k(adata.layers[layer])
    return render(kind, adata, data, gene, groupby, transcript_data, figsize, **options)


def isoform_heatmap(
    adata,
    gene,
    groupby,
    *,
    transcript_data=None,
    transcripts=None,
    top_n=2,
    groups=None,
    layer="counts",
    figsize=None,
    cmap="magma",
    show_percentages=True,
    add_gex_band=False,
) -> Figure:
    """Plot pooled transcript fractions (PSI) from raw counts. NA means no gene counts.

    Set add_gex_band=True with a full library to show mean per-observation
    gene counts per 10,000. Leave it off for gene panels or filtered matrices.
    """
    return _plot(
        "heatmap",
        adata,
        gene,
        groupby,
        transcript_data,
        transcripts,
        top_n,
        groups,
        layer,
        figsize,
        cmap=cmap,
        show_percentages=show_percentages,
        add_gex_band=add_gex_band,
    )


def isoform_dotplot(
    adata,
    gene,
    groupby,
    *,
    transcript_data=None,
    transcripts=None,
    top_n=2,
    groups=None,
    layer="counts",
    figsize=None,
    cmap="magma",
    psi_threshold=0.05,
) -> Figure:
    """Colour dots by pooled PSI. Area shows the percentage of all observations
    in the group whose individual PSI exceeds psi_threshold. Cells or spots
    without gene counts stay in the denominator.
    """
    return _plot(
        "dotplot",
        adata,
        gene,
        groupby,
        transcript_data,
        transcripts,
        top_n,
        groups,
        layer,
        figsize,
        cmap=cmap,
        psi_threshold=psi_threshold,
    )


def isoform_replicates(
    adata,
    gene,
    groupby,
    replicate,
    *,
    transcript_data=None,
    transcripts=None,
    top_n=2,
    groups=None,
    layer="counts",
    figsize=None,
) -> Figure:
    """Plot one pooled PSI per observed group and replicate from obs[replicate].

    Missing replicate labels and pairs without gene counts contribute no point.
    This is a descriptive plot with no statistical test.
    """
    return _plot(
        "replicates",
        adata,
        gene,
        groupby,
        transcript_data,
        transcripts,
        top_n,
        groups,
        layer,
        figsize,
        replicate=replicate,
    )


def isoform_stacked_bar(
    adata,
    gene,
    groupby,
    *,
    transcript_data=None,
    transcripts=None,
    top_n=2,
    groups=None,
    layer="counts",
    figsize=None,
    show_percentages=True,
) -> Figure:
    """Stack pooled PSI by group. Other combines all remaining measured isoforms."""
    return _plot(
        "stacked_bar",
        adata,
        gene,
        groupby,
        transcript_data,
        transcripts,
        top_n,
        groups,
        layer,
        figsize,
        show_percentages=show_percentages,
    )


def isoform_violin(
    adata,
    gene,
    groupby,
    *,
    transcript_data=None,
    transcripts=None,
    top_n=2,
    groups=None,
    layer="counts",
    figsize=None,
) -> Figure:
    """Plot counts per observation including zeros, with a mark at the arithmetic mean.

    The density is drawn on a log1p scale. Ticks show raw counts. A point
    replaces the density for a single observation or a constant group.
    """
    return _plot(
        "violin", adata, gene, groupby, transcript_data, transcripts, top_n, groups, layer, figsize
    )


def qc_metrics(
    adata, groupby=None, *, metrics=None, groups=None, layer="counts", figsize=None
) -> Figure:
    """Compare per-cell or per-spot QC using medians and 5th, 25th, 75th and 95th percentiles.

    Use metrics to choose observation columns returned by pp.calculate_qc_metrics,
    e.g. ["total_counts", "pct_counts_assigned"]. Values are recomputed from
    the selected layer. Only finite values contribute to a metric's percentiles.
    """
    return _renderer(qc=True)("metrics", adata, groupby, groups, layer, figsize, metrics=metrics)


def isoforms_per_gene(
    adata, groupby=None, *, groups=None, min_counts=1, layer="counts", figsize=None
) -> Figure:
    """Plot the distribution of detected isoforms among genes with at least one.

    Each transcript needs min_counts pooled counts within a group.
    See get.isoforms_per_gene for the underlying gene-by-group table.
    """
    return _renderer(qc=True)(
        "isoforms", adata, groupby, groups, layer, figsize, min_counts=min_counts
    )


def transcript_lengths(
    adata, groupby=None, *, groups=None, min_counts=1, layer="counts", figsize=None
) -> Figure:
    """Compare spliced lengths (kb) of detected transcripts with attached GTF models.

    Each exact transcript ID contributes once per group after reaching min_counts.
    The matched and total counts show coverage of the available annotation.
    """
    return _renderer(qc=True)(
        "lengths", adata, groupby, groups, layer, figsize, min_counts=min_counts
    )


def transcript_biotypes(
    adata, groupby=None, *, groups=None, min_counts=1, layer="counts", figsize=None
) -> Figure:
    """Show GTF biotypes among distinct detected transcripts in each group.

    Retain unmodelled transcripts as "No model". A matched transcript with
    no biotype is "Unknown". The five most frequent named types are shown
    individually. Less frequent types are combined as "Other".
    """
    return _renderer(qc=True)(
        "biotypes", adata, groupby, groups, layer, figsize, min_counts=min_counts
    )
