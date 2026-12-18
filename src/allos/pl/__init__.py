"""Isoform, quality-control and SwitchSearch plots. Matplotlib is loaded only when drawing a figure.

By default each function returns a Matplotlib Figure. Isoform plots use a gene symbol
or stable ID. Grouped plots use an obs column. Coordinate plots can rank transcripts
with or without grouping. The default shows the two highest mean usage values. Pass
top_n=None for all or transcripts for specific IDs in display order. All
measured transcripts of the gene contribute to usage, including unmodelled
ones. Models come from the AnnData or a standalone TranscriptData.
Use highlight=True to colour differing exonic bases or an event code such
as "SE" for one kind of difference. Full colour is the default. Adaptive
spacing is schematic. Pass intron_scale=1 for genomic distance.
Use label_event="SE" in transcripts or grouped plots to annotate the
length of a single cassette exon, even when both tracks are in full colour.
"""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING

from .._usage import usage

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    from ._explorer import isoform_cell_heatmap, isoform_codetection, isoform_expression
    from ._overview import gene_body_coverage, qc_overview
    from ._profiles import coverage_tracks
    from ._proteins import proteins
    from ._regions import group_embedding
    from ._style import figure_style

_PUBLIC = {
    "isoform_cell_heatmap": ("_explorer", "isoform_cell_heatmap"),
    "isoform_codetection": ("_explorer", "isoform_codetection"),
    "isoform_expression": ("_explorer", "isoform_expression"),
    "proteins": ("_proteins", "proteins"),
    "qc_overview": ("_overview", "qc_overview"),
    "gene_body_coverage": ("_overview", "gene_body_coverage"),
    "group_embedding": ("_regions", "group_embedding"),
    "coverage_tracks": ("_profiles", "coverage_tracks"),
    "figure_style": ("_style", "figure_style"),
}

__all__ = [
    "qc_overview",
    "gene_body_coverage",
    "group_embedding",
    "coverage_tracks",
    "figure_style",
    "transcripts",
    "proteins",
    "switch_matrix",
    "switch_volcano",
    "switch_effects",
    "switch_concordance",
    "isoform_similarity",
    "coverage",
    "read_structures",
    "isoform_embedding",
    "isoform_codetection",
    "isoform_density",
    "isoform_heatmap",
    "isoform_cell_heatmap",
    "isoform_expression",
    "isoform_dotplot",
    "isoform_replicates",
    "isoform_stacked_bar",
    "isoform_violin",
    "qc_metrics",
    "qc_scatter",
    "count_rank",
    "length_bias",
    "compare_gene_counts",
    "compare_qc",
    "spatial_qc",
    "isoforms_per_gene",
    "transcript_lengths",
    "transcript_biotypes",
]


def _renderer(module="_render", function="render"):
    return getattr(import_module(f".{module}", __name__), function)


def __getattr__(name):
    """Expose the actual signatures and docstrings without importing Matplotlib at startup."""
    if name not in _PUBLIC:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = _renderer(*_PUBLIC[name])
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()).union(__all__))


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
    band = options.pop("add_gex_band", False)
    if not isinstance(band, (bool, str)) or (
        isinstance(band, str) and (not band or band == groupby)
    ):
        raise ValueError("Use add_gex_band=True, False or the name of a full-library count column.")
    if "pseudobulk" in adata.uns.get("allos", {}) and (kind in ("dotplot", "violin") or band):
        raise ValueError("This plot requires individual cells or spots. Use the original AnnData.")
    render = _renderer()
    data = usage(
        adata, gene, groupby, transcripts=transcripts, top_n=top_n, groups=groups, layer=layer
    )
    if kind == "replicates":
        options["donors"] = data.replicates(adata, options["replicate"])
    if kind == "dotplot":
        options["sizes"] = data.prevalence(options["psi_threshold"])
    if band:
        options["gex"] = data.cp10k(
            adata.layers[layer], obs=adata.obs, library_key=band if isinstance(band, str) else None
        )
    return render(kind, adata, data, gene, groupby, transcript_data, figsize, **options)


def transcripts(
    adata,
    gene,
    groupby=None,
    *,
    transcripts=None,
    transcript_data=None,
    top_n=2,
    groups=None,
    layer="counts",
    highlight=False,
    intron_scale="auto",
    label_event=None,
    ax=None,
    show_axis=True,
    figsize=None,
) -> Figure:
    """Plot annotated exon structures alone, using the same selection as transcript_events.

    Use an AnnData or standalone TranscriptData. Set highlight=True to mute
    shared exonic sequence, or use one event code such as "MXE" or "TES".
    Only selected transcripts are compared. CDS-only changes affect thickness
    but do not count as exon differences. Adaptive spacing is schematic.
    Numeric intron_scale in (0,1] preserves exon lengths and shortens introns
    by a fixed factor. Use 1 for an uncompressed genomic axis.
    Supply ax to place tracks in an existing figure. Set show_axis=False
    for compact rows with transcript IDs and lengths in nucleotides.
    label_event="SE" marks the length of the differing region for a single
    cassette exon. This works independently of highlight. Choose a code
    with one distinct exonic region among the selected transcripts.
    """
    return _renderer("_tracks", "standalone")(
        adata,
        gene,
        groupby,
        transcripts=transcripts,
        transcript_data=transcript_data,
        top_n=top_n,
        groups=groups,
        layer=layer,
        highlight=highlight,
        intron_scale=intron_scale,
        label_event=label_event,
        ax=ax,
        show_axis=show_axis,
        figsize=figsize,
    )


def isoform_heatmap(
    adata,
    gene,
    groupby,
    *,
    transcript_data=None,
    highlight=False,
    intron_scale="auto",
    label_event=None,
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
    gene counts per 10,000. For gene panels or filtered matrices, pass an obs
    column name such as add_gex_band="library_counts" containing the original
    full-library count totals. Empty libraries are excluded from the mean.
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
        highlight=highlight,
        intron_scale=intron_scale,
        label_event=label_event,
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
    highlight=False,
    intron_scale="auto",
    label_event=None,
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
        highlight=highlight,
        intron_scale=intron_scale,
        label_event=label_event,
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
    highlight=False,
    intron_scale="auto",
    label_event=None,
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
        highlight=highlight,
        intron_scale=intron_scale,
        label_event=label_event,
        replicate=replicate,
    )


def isoform_stacked_bar(
    adata,
    gene,
    groupby,
    *,
    transcript_data=None,
    highlight=False,
    intron_scale="auto",
    label_event=None,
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
        highlight=highlight,
        intron_scale=intron_scale,
        label_event=label_event,
        show_percentages=show_percentages,
    )


def isoform_violin(
    adata,
    gene,
    groupby,
    *,
    transcript_data=None,
    highlight=False,
    intron_scale="auto",
    label_event=None,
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
        "violin",
        adata,
        gene,
        groupby,
        transcript_data,
        transcripts,
        top_n,
        groups,
        layer,
        figsize,
        highlight=highlight,
        intron_scale=intron_scale,
        label_event=label_event,
    )


def isoform_embedding(
    adata,
    gene,
    *,
    basis="umap",
    metric="counts",
    min_gene_counts=1,
    groupby=None,
    transcript_data=None,
    highlight=False,
    intron_scale="auto",
    transcripts=None,
    top_n=2,
    layer="counts",
    layout="above",
    compact=False,
    show_transcripts=True,
    cmap=None,
    size=None,
    figsize=None,
    ax=None,
    show=None,
) -> Figure | Axes | list[Axes] | None:
    """Map isoform expression or usage at the original cells or spots using Scanpy.

    Use basis="spatial" for image coordinates (downward y) or another obsm
    key such as "umap" for X_umap. Counts and CP10k have log1p colour spacing
    with ticks in original units. Use metric="detection" for presence or
    metric="psi" for usage among all isoforms of this gene. For PSI, grey
    marks missing estimates, including gene counts below min_gene_counts.
    CP10k requires a full library. All values use a named raw count layer.

    Show two transcripts by default, top_n=None for all, or transcripts for
    exact IDs in display order. Optional groupby affects ranking only. Set
    layout="left" for rows or "above" for a grid with models over the maps.
    Use compact=True to centre transcript IDs and shorten the support labels.
    Use an attached GTF or pass transcript_data. Without models, show IDs.
    Pass ax for one map without structure. show=False returns the map axes.
    """
    return _renderer("_maps")(
        adata,
        gene,
        basis=basis,
        metric=metric,
        min_gene_counts=min_gene_counts,
        groupby=groupby,
        transcript_data=transcript_data,
        transcripts=transcripts,
        top_n=top_n,
        layer=layer,
        layout=layout,
        compact=compact,
        show_transcripts=show_transcripts,
        highlight=highlight,
        intron_scale=intron_scale,
        cmap=cmap,
        size=size,
        figsize=figsize,
        ax=ax,
        show=show,
    )


def isoform_density(
    adata,
    gene,
    *,
    basis="umap",
    bandwidth=None,
    adjust=1.0,
    groupby=None,
    transcript_data=None,
    highlight=False,
    intron_scale="auto",
    transcripts=None,
    top_n=2,
    layer="counts",
    layout="above",
    compact=False,
    show_transcripts=True,
    cmap=None,
    size=None,
    figsize=None,
    ax=None,
    show=None,
) -> Figure | Axes | list[Axes] | None:
    """Show where transcript counts concentrate in a UMAP or tissue section.

    Each transcript has a Gaussian density weighted once by raw counts and
    normalised to unit mass. All maps share a bandwidth in coordinate units
    and a colour scale relative to the largest displayed density. Empty
    transcripts have zero density. Interpret this as a distribution over
    coordinates. Cell density affects it and it does not estimate local PSI.

    bandwidth defaults to the root mean square axis SD times n**(-1/6).
    adjust multiplies this bandwidth or one supplied explicitly. Transcript
    selection, layouts, axes and return types follow isoform_embedding.
    """
    return _renderer("_maps")(
        adata,
        gene,
        basis=basis,
        metric="counts",
        min_gene_counts=1,
        density=dict(bandwidth=bandwidth, adjust=adjust),
        groupby=groupby,
        transcript_data=transcript_data,
        transcripts=transcripts,
        top_n=top_n,
        layer=layer,
        layout=layout,
        compact=compact,
        show_transcripts=show_transcripts,
        highlight=highlight,
        intron_scale=intron_scale,
        cmap=cmap,
        size=size,
        figsize=figsize,
        ax=ax,
        show=show,
    )


def qc_metrics(
    adata,
    groupby=None,
    *,
    metrics=None,
    axis="obs",
    kind=None,
    log=False,
    groups=None,
    layer="counts",
    stripplot=False,
    palette=None,
    ax=None,
    show=None,
    figsize=None,
) -> Figure | Axes | list[Axes] | None:
    """Inspect depth and detection across cells, spots or transcripts.

    Without grouping, show histograms. Use axis="var" for transcript support.
    With groupby, show median, middle 50% and 5th–95th percentiles. Use
    kind="violin" for densities and stripplot=True for individual observations.
    The dots use a reproducible sample of at most 1,500 observations per group.
    All finite observations contribute to quartiles.
    A palette maps group labels to colours or supplies one colour per group.
    Log spacing preserves original ticks and raw quartiles. Undefined values
    are omitted per metric.

    Pass ax for a single histogram or violin. By default return a Figure.
    show=False returns the plotting Axes or a list of Axes. show=True displays it.
    """
    if kind is None:
        kind = "hist" if groupby is None else "summary"
    if kind == "summary":
        if axis != "obs" or log:
            raise ValueError("Summary intervals use untransformed observation metrics.")
        if ax is not None or stripplot:
            raise ValueError("Use kind='violin' for ax or stripplot with groups.")
        fig = _renderer("_quality")(
            "metrics", adata, groupby, groups, layer, figsize, metrics=metrics, palette=palette
        )
        return _renderer("_style", "display")(fig, show, fig.axes[1:])
    return _renderer("_distributions", "distributions")(
        adata,
        groupby,
        groups,
        layer,
        figsize,
        metrics=metrics,
        kind=kind,
        axis=axis,
        log=log,
        stripplot=stripplot,
        palette=palette,
        ax=ax,
        show=show,
    )


def qc_scatter(
    adata,
    x=None,
    y=None,
    *,
    axis="obs",
    log=False,
    layer="counts",
    min_counts=None,
    min_transcripts=None,
    color=None,
    palette=None,
    ax=None,
    show=None,
    figsize=None,
) -> Figure | Axes | None:
    """Compare two QC metrics with Spearman correlation and marginal distributions.

    Defaults to assigned counts versus detected transcripts. On axis="var"
    compare transcript counts with the number of supporting cells or spots.
    For spliced length versus abundance, use axis="var", x="transcript_length",
    y="total_counts". Only finite pairs contribute. log=True uses log1p spacing
    with original units. Set min_counts and/or min_transcripts on the default
    axes to preview the inclusive filter_cells rules.

    Use color for an obs (or var) column. Points use continuous values or
    categorical colours from palette or uns["{color}_colors"]. Without color,
    dense clouds use hexagonal bins. Pass ax for a single panel without
    marginals. By default return a Figure. show=False returns the main Axes.
    """
    return _renderer("_distributions", "scatter")(
        adata,
        x,
        y,
        axis=axis,
        layer=layer,
        log=log,
        figsize=figsize,
        min_counts=min_counts,
        min_transcripts=min_transcripts,
        color=color,
        palette=palette,
        ax=ax,
        show=show,
    )


def count_rank(adata, *, axis="obs", min_counts=None, layer="counts", figsize=None) -> Figure:
    """Rank cells or spots (axis="obs") or transcripts (axis="var") by assigned counts.

    Set min_counts to mark a candidate cutoff and the cumulative share
    of counts it would retain. A tie at the threshold retains every tied entry.
    No automatic cutoff is inferred.
    """
    return _renderer("_distributions", "rank")(
        adata, axis=axis, min_counts=min_counts, layer=layer, figsize=figsize
    )


def isoforms_per_gene(
    adata, groupby=None, *, groups=None, min_counts=1, layer="counts", figsize=None
) -> Figure:
    """Plot the distribution of detected isoforms among genes with at least one.

    Each transcript needs min_counts pooled counts within a group.
    See get.isoforms_per_gene for the underlying gene-by-group table.
    """
    return _renderer("_quality")(
        "isoforms", adata, groupby, groups, layer, figsize, min_counts=min_counts
    )


def transcript_lengths(
    adata,
    groupby=None,
    *,
    groups=None,
    min_counts=1,
    weight_by_counts=False,
    layer="counts",
    figsize=None,
) -> Figure:
    """Show the distribution of spliced GTF lengths in kb for matched detections.

    Each detected ID contributes once. Set weight_by_counts=True for the
    ungrouped histogram weighted by assigned counts. These are model lengths,
    not sequenced read lengths. With groupby, show group-specific intervals
    and the fraction of detected transcripts with a matched model.
    """
    if groupby is None:
        if groups is not None:
            raise ValueError("groups requires groupby.")
        return _renderer("_lengths", "distribution")(
            adata,
            layer=layer,
            min_counts=min_counts,
            weight_by_counts=weight_by_counts,
            figsize=figsize,
        )
    if weight_by_counts:
        raise ValueError("weight_by_counts requires an ungrouped length histogram.")
    return _renderer("_quality")(
        "lengths", adata, groupby, groups, layer, figsize, min_counts=min_counts
    )


def length_bias(
    adata, *, min_counts=1, transcript_data=None, layer="counts", figsize=None
) -> Figure:
    """Compare detected lengths with the available reference population.

    Defaults to all measured transcripts with a matched GTF model, including
    measured zeros. Supply the original TranscriptData to use all reference
    models instead. Compare bin shares, their ratio and cumulative shares.
    These differences alone cannot establish technical length bias.
    """
    return _renderer("_lengths", "bias")(
        adata, layer=layer, min_counts=min_counts, transcript_data=transcript_data, figsize=figsize
    )


def transcript_biotypes(
    adata, groupby=None, *, groups=None, min_counts=1, layer="counts", figsize=None
) -> Figure:
    """Show GTF biotypes among distinct detected transcripts in each group.

    Retain unmodelled transcripts as "No model". A matched transcript with
    no biotype is "Unknown". The five most frequent named types are shown
    individually. Less frequent types are combined as "Other".
    """
    return _renderer("_quality")(
        "biotypes", adata, groupby, groups, layer, figsize, min_counts=min_counts
    )


def spatial_qc(
    adata, *, layer="counts", min_counts=None, min_transcripts=None, figsize=None
) -> Figure:
    """Map assigned counts and transcript detections in tissue image coordinates.

    Uses Scanpy on obsm["spatial"] (x, y with y increasing downwards).
    Pass either or both thresholds for a third map of the filter_cells preview.
    Requires allos[scanpy]. Leaves the input unchanged.
    """
    return _renderer("_spatial")(
        adata, layer=layer, min_counts=min_counts, min_transcripts=min_transcripts, figsize=figsize
    )


def compare_qc(
    datasets, groupby=None, *, layer="counts", min_counts=None, min_transcripts=None, figsize=None
) -> Figure:
    """Compare named transcript datasets or groups within a single AnnData.

    Each row shows the unfiltered sample size and per-observation medians.
    With either threshold, compare the percentages of observations and counts
    retained. Dots show medians and thick lines span the middle 50% of each group.
    Each metric uses a common scale across rows. Retention uses 0–100%.
    See get.compare_qc for exact values, including empty and assignment rates.
    """
    return _renderer("_comparison", "libraries")(
        datasets,
        groupby=groupby,
        layer=layer,
        min_counts=min_counts,
        min_transcripts=min_transcripts,
        figsize=figsize,
    )


def compare_gene_counts(
    adata,
    other,
    *,
    labels=("A", "B"),
    layer="counts",
    other_layer="counts",
    scale="counts",
    figsize=None,
) -> Figure:
    """Show correlation and Bland–Altman differences of pooled gene abundances.

    Both panels use shared genes detected in either object and natural log1p
    values. Use scale="cpm" for counts per million over shared genes, or
    "counts" for raw totals. Differences are B minus A. Dashed limits are
    the mean difference plus and minus 1.96 sample standard deviations.
    No barcode matching is performed. See get.compare_gene_counts for the table.
    """
    return _renderer("_comparison")(
        adata,
        other,
        labels=labels,
        layer=layer,
        other_layer=other_layer,
        scale=scale,
        figsize=figsize,
    )


def coverage(
    adata=None,
    gene=None,
    *,
    bam=None,
    bigwig=None,
    region=None,
    groupby=None,
    groups=None,
    transcript_data=None,
    transcripts=None,
    top_n=2,
    layer="counts",
    sample_key="sample",
    barcode_key=None,
    barcode_tag="CB",
    strip_suffix=False,
    min_mapq=0,
    exclude_flags=None,
    normalization="raw",
    padding=60,
    intron_scale=0.3,
    highlight=False,
    show_junctions=True,
    palette=None,
    figsize=None,
    show=None,
) -> Figure | list[Axes] | None:
    """Draw BAM depth and splice junction support or precomputed BigWigs with Trackplot.

    Use a gene with annotations or an exact zero-based half-open region=(chrom, start, end).
    Pass an indexed BAM or a sample-to-BAM mapping. See al.get.coverage for matching,
    filtering and pooling. With normalization="per_1000_cells", arc heights scale
    with depth and labels retain raw read counts. No UMI deduplication is performed.
    For BigWigs pass one file or a label-to-file mapping. Values are used as stored
    and there are no splice arcs. TranscriptData alone suffices for bulk tracks.

    With AnnData, ``top_n`` follows isoform usage in the selected groups.
    A barcode-indexed DataFrame needs ``transcript_data`` and uses GTF order.
    Pass ``transcripts`` for explicit IDs or ``top_n=None`` for all. The selection
    affects only the annotation. Padding is in bases. Use ``intron_scale=1``
    for a genomic axis or "auto" for adaptive spacing. highlight=True or an event
    code shades model differences across the tracks. See Zhang et al. (2023), doi:10.1371/journal.pcbi.1011477.
    """
    return _renderer("_coverage")(
        "coverage",
        adata,
        gene,
        bam,
        bigwig=bigwig,
        normalization=normalization,
        interval=region,
        sample_key=sample_key,
        strip_suffix=strip_suffix,
        exclude_flags=exclude_flags,
        groupby=groupby,
        groups=groups,
        transcript_data=transcript_data,
        transcripts=transcripts,
        top_n=top_n,
        layer=layer,
        barcode_key=barcode_key,
        barcode_tag=barcode_tag,
        min_mapq=min_mapq,
        padding=padding,
        intron_scale=intron_scale,
        highlight=highlight,
        show_junctions=show_junctions,
        palette=palette,
        figsize=figsize,
        show=show,
    )


def read_structures(
    adata=None,
    gene=None,
    *,
    bam,
    region=None,
    groupby=None,
    groups=None,
    transcript_data=None,
    transcripts=None,
    top_n=2,
    layer="counts",
    sample_key="sample",
    barcode_key=None,
    barcode_tag="CB",
    strip_suffix=False,
    min_mapq=0,
    exclude_flags=None,
    padding=60,
    intron_scale=0.3,
    highlight=False,
    max_reads=50,
    random_state=0,
    palette=None,
    figsize=None,
    show=None,
) -> Figure | list[Axes] | None:
    """Draw selected BAM alignments as individual Trackplot rows.

    The same barcode, locus and transcript rules apply as in ``coverage``.
    Each block is aligned sequence and each connector is a splice junction.
    At most ``max_reads`` alignments per group are sampled using ``random_state``.
    Use ``None`` to display every alignment. This does not change coverage.
    """
    return _renderer("_coverage")(
        "read_structures",
        adata,
        gene,
        bam,
        interval=region,
        sample_key=sample_key,
        strip_suffix=strip_suffix,
        exclude_flags=exclude_flags,
        groupby=groupby,
        groups=groups,
        transcript_data=transcript_data,
        transcripts=transcripts,
        top_n=top_n,
        layer=layer,
        barcode_key=barcode_key,
        barcode_tag=barcode_tag,
        min_mapq=min_mapq,
        padding=padding,
        intron_scale=intron_scale,
        highlight=highlight,
        max_reads=max_reads,
        random_state=random_state,
        palette=palette,
        figsize=figsize,
        show=show,
    )


def switch_matrix(
    results,
    *,
    groups=None,
    stat="hits",
    fdr=0.05,
    min_delta=0.10,
    effect="auto",
    labels=None,
    figsize=None,
) -> Figure:
    """Plot the lower triangle of get.switch_matrix, with a dash for untested pairs.

    Supply a single results DataFrame or a mapping of panel names to separate
    results for a shared scale. stat selects 'hits', 'leaders', 'tested' or
    'fraction'. Use labels to map original group names to short display names.
    """
    from collections.abc import Mapping

    from ..get import switch_matrix as compute

    tables = results if isinstance(results, Mapping) else {None: results}
    if not tables:
        raise ValueError("Provide at least one result table.")
    matrices = {
        key: compute(value, groups=groups, stat=stat, fdr=fdr, min_delta=min_delta, effect=effect)
        for key, value in tables.items()
    }
    return _renderer("_switch_matrix")(matrices, stat=stat, labels=labels, figsize=figsize)


def isoform_similarity(
    adata,
    groupby,
    *,
    transcripts=None,
    groups=None,
    layer="counts",
    cluster=False,
    labels=None,
    figsize=None,
) -> Figure:
    """Show Spearman correlations between mean cell or spot PSI profiles.

    Use the original observations. See get.isoform_similarity for missing data
    and panel rules. Pass cluster=True to reorder both axes by complete linkage.
    """
    from ..get import isoform_similarity as compute

    table = compute(
        adata, groupby, transcripts=transcripts, groups=groups, layer=layer, cluster=cluster
    )
    return _renderer("_switch_matrix")(
        {None: table}, stat="similarity", labels=labels, figsize=figsize
    )


def switch_volcano(
    results,
    *,
    pairs=None,
    fdr=0.05,
    min_delta=0.10,
    effect="auto",
    signed=False,
    top_n=5,
    ncols=3,
    max_log=None,
    compact=False,
    labels=None,
    figsize=None,
) -> Figure:
    """Plot gene Δπ against the original gene-level BH adjustment for each pair.

    Pass a (first, second) tuple or a list of tuples in the original order.
    Use signed=True with level='transcript' to orient the gene magnitude by
    the largest absolute tested ΔPSI (first minus second, ties by transcript ID).
    This direction depends on the selected transcript. The default Δπ is unsigned.
    Annotate up to top_n hits per pair, smallest q first. Values beyond max_log
    and numerical zeros are drawn at the cap. See get.switch_matrix for hit rules.
    Set compact=True for a single publication row (up to ncols pairs).
    labels maps group names to short display names without changing the contrasts.
    """
    import numpy as np

    from .._switch_results import _keys, prepare, representative, select_pairs
    from ..tl import _integer

    top_n = _integer("top_n", top_n, 5, 0)
    ncols = _integer("ncols", ncols, 3)
    genes, tx, available = prepare(
        results, fdr=fdr, min_delta=min_delta, effect=effect, detail=signed
    )
    pairs = select_pairs(available, pairs)
    if signed:
        keys = _keys(genes)
        shifts = representative(tx)[[*keys, "delta_psi"]]
        genes = genes.merge(shifts, how="left", on=keys, validate="one_to_one")
        if (genes.delta_psi.fillna(0).eq(0) & genes.effect.gt(1e-12)).any():
            raise ValueError("Cannot assign direction without a nonzero tested shift.")
        genes["effect"] *= np.sign(genes.delta_psi)
    genes = genes[genes.set_index(["group_1", "group_2"]).index.isin(pairs)]
    return _renderer("_volcano")(
        genes,
        pairs,
        fdr=fdr,
        min_delta=min_delta,
        top_n=top_n,
        ncols=ncols,
        signed=signed,
        max_log=max_log,
        compact=compact,
        labels=labels,
        figsize=figsize,
    )


def switch_effects(
    results,
    *,
    pair=None,
    genes=None,
    top_n=10,
    fdr=0.05,
    min_delta=0.10,
    effect="auto",
    figsize=None,
) -> Figure:
    """Show PSI endpoints for each gene's most shifted tested transcript.

    Supply level='transcript' and the original ordered pair. Within each gene
    break ties by transcript ID. Rank hits first, then absolute ΔPSI and gene q.
    Restrict genes by symbol or ID. Pass top_n=None to show all selected genes.
    Both points and hit rules follow effect as in get.switch_matrix.
    """
    from .._switch_results import prepare, representative, select_pairs
    from ..tl import _integer

    top_n = _integer("top_n", top_n, None)
    _, tx, available = prepare(results, fdr=fdr, min_delta=min_delta, effect=effect, detail=True)
    selected = select_pairs(available, pair)
    if len(selected) != 1:
        raise ValueError("Select one ordered pair.")
    a, b = selected[0]
    rows = representative(tx[tx.group_1.eq(a) & tx.group_2.eq(b)])
    if rows.empty:
        raise ValueError("No tested transcripts for this pair.")
    if genes is not None:
        requested = [genes] if isinstance(genes, str) else list(genes)
        ids = rows.get("gene_id", rows.gene_symbol)
        if not requested or set(requested) - set(ids) - set(rows.gene_symbol):
            raise ValueError("Select genes tested in this comparison.")
        rows = rows[ids.isin(requested) | rows.gene_symbol.isin(requested)]
    rows = rows.sort_values(
        ["hit", "magnitude", "p_value_adj", "gene_symbol"], ascending=[False, False, True, True]
    )
    return _renderer("_switch_effects")(rows.iloc[:top_n], (a, b), figsize=figsize)


def switch_concordance(
    first,
    second,
    *,
    pair,
    labels=("First", "Second"),
    top_n=5,
    fdr=0.05,
    min_delta=0.10,
    figsize=None,
) -> Figure:
    """Compare signed pooled ΔPSI for the same transcript in two result tables.

    Pass complete level='transcript' results from the same method and the
    same ordered pair. Genes need identical measured transcript sets. The
    jointly tested transcript with the largest absolute shift in either table
    represents each gene. Both axes show pooled first-group minus second-group
    PSI. Each screen keeps its own gene q-values. Agreement is descriptive.
    """
    from ..tl import _integer

    return _renderer("_concordance")(
        first,
        second,
        pair=pair,
        labels=labels,
        top_n=_integer("top_n", top_n, 5, 0),
        fdr=fdr,
        min_delta=min_delta,
        figsize=figsize,
    )
