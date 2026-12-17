# Migrating Allos one module at a time

The [original nbdev implementation](../legacy) is a snapshot of [main at 8676711](https://github.com/Eamonmca/allos/tree/8676711ce8d6adb0a43518691a5c830d3510a1a1). It stays outside package discovery, builds and test collection. The active source is [src/allos](../src/allos).

## 1. Datasets

**Implemented.** The original three offline loaders retain the original names and return types. Importing `allos as al` makes them available directly through `al.datasets`. The [tests](../tests/test_datasets.py) cover counts, identifier consistency, indexed read access and object independence.

Use `al.datasets.mouse_e18("s190")` and `al.datasets.mouse_e18("s951")` for the two offline SiCeLoRe panels. See [concatenation](#8-concatenation) for how to combine them.

## 2. Count input

**Implemented for local testing.** The [count tutorial](tutorials/03_count_input.ipynb) runs offline. The [source notes](counts.md) describe the public inputs used for testing.

### Choosing counts

```python
import allos as al

print(al.io.inspect_counts(adata))
ready = al.io.from_anndata(adata)
counts = ready.layers["counts"]
```

The importer creates a separate in-memory AnnData. The count layer is a CSR matrix. Working values in `.X` can be normalised independently. This costs a second matrix when starting from raw counts. The count layer remains writable, so always direct transformations at the working matrix.

| Where the original counts are | Selection |
| --- | --- |
| A layer called `counts` | `al.io.from_anndata(adata)` prefers that layer. The working `.X` is preserved, including normalised values. |
| Only `.X` | `al.io.from_anndata(adata)` starts with two independent copies of the original counts. |
| `.X` alongside other matrices | `al.io.from_anndata(adata, layer="X")` explicitly selects the working matrix. |
| Another named layer | `al.io.from_anndata(adata, layer="umi")` selects that layer and retains the working `.X`. |
| A verified raw snapshot | `al.io.from_anndata(adata, use_raw=True)` uses `.raw.X` and its own `.raw.var`. Both output matrices start from those counts. |

A missing or invalid requested source raises an error. When several matrices are present without a `counts` layer, choose one explicitly. Use `transcript_key="transcriptId"` to take unique transcript identifiers from a column of the selected feature table. The result carries `.obs`, the selected `.var`, `.obsm`, `.obsp` and `.uns`. Extra layers, raw snapshots and feature embeddings stay in the original object. The inspection reports numeric checks without printing cell or transcript IDs. These checks cannot prove the identity or provenance of a count matrix.

### New matrices and pipeline files

`al.io.from_counts(counts, obs=cells, var=transcripts)` accepts a labelled DataFrame or a NumPy or SciPy matrix. For a DataFrame, the count labels determine order and the metadata must match exactly. For unlabelled matrices, supply indexed metadata in matrix order. Keep transcript versions and novel IDs. Every transcript needs a symbol in `.var["gene_symbol"]`. Stable gene IDs in `.var["gene_id"]` are optional. If a legacy `gene_id` column contains symbols, pass `gene_symbols="gene_id"` at import.

For a small long table with one entry per cell and transcript, use the following conversion only if the source omits pairs with zero counts. For larger inputs prefer sparse matrices.

```python
assert table["count"].notna().all()
counts = table.pivot(index="cell", columns="transcript_id", values="count").fillna(0)
symbols = table[["transcript_id", "gene_symbol"]].drop_duplicates().set_index("transcript_id")
ready = al.io.from_counts(counts, gene_symbols=symbols["gene_symbol"])
```

Each file reader takes a path and an optional `sample=` label. Use `gene_symbols=` with a dictionary or Series keyed by exact transcript ID when the file lacks symbols. SiCeLoRe uses `geneId` for symbols by default. The readers preserve observation IDs and initialise independent `.X` and `.layers["counts"]` matrices. Inputs must be finite, nonnegative whole counts. Whole-valued floats such as 3.0 are accepted. Fractional estimates, including some bambu and IsoQuant outputs, are rejected without rounding. Avoid TPM, CPM and log expression.

| Reader | Input and output conventions |
| --- | --- |
| `read_sicelore` | TSV with `geneId`, `transcriptId`, optional `nbExons`, then barcodes. The sparse `.obsm["unassigned"]` holds `undef` counts by gene, in `.uns["unassigned_genes"]` order. The small CBS1 dataset exposes these as a labelled table for convenience. |
| `read_isoquant` | Single-sample, wide grouped or linear grouped transcript count TSV, or the `.matrix.mtx` path with matching feature and barcode files. Missing linear pairs mean zero. Summary rows beginning with `__` go into `.obsm["summary"]`. An ungrouped file yields one observation. Verify whether grouped IDs represent cells or samples. |
| `read_wf_single_cell` | Raw transcript MEX folder. The first feature column supplies transcript IDs, with column two used for ONT placeholders such as `unknown_00000`. Original feature fields and barcode suffixes are kept. |
| `read_flames` | CSV with `transcript_id` and `gene_id` before the barcode columns. Novel identifiers are preserved. |

All readers support gzip. During future module ports, functions requiring counts should default to `.layers["counts"]` and fail clearly if it is missing. Restrict the legacy `.X` fallback to the import step.

## 3. Transcript annotation and persistence

**Implemented for review.** Use `al.TranscriptData(gtf)` or `al.io.read_gtf(gtf)` for a standalone reference. `al.pp.annotate_transcripts(adata, td)` replaces legacy registration. After `ad.read_h5ad(path)`, use `al.get.transcripts(adata)` to retrieve measured models. See the [round-trip example](tutorials/04_transcript_data.ipynb).

- Attachment matches exact transcript IDs, preserves all count columns and warns about partial coverage. Use the full count set for usage denominators.
- Range queries return pandas DataFrames. Coordinates are zero-based, end-exclusive and sorted by genomic position. Exon pairs now follow start, end order. Table methods retain full transcript IDs.
- The standalone reference can supply `gene_symbols=td.gene_symbols` to count readers. A GTF with missing names still needs a source of symbols for those transcripts.
- Sequence queries use pysam, included with Allos. Pass `reference_fasta=` when loading a GTF or retrieving the models. The FASTA is opened only for sequence queries and may need a local index.
- `al.io.from_anndata` imports counts and preserves aligned Allos models. It omits legacy live registrations with a warning. Reattach the GTF explicitly. Use native AnnData I/O for a complete analysis.
- Pigeon classification and splicing-event analysis remain in the legacy implementation.

## 4. Basic isoform plots

**Draft for review.** The [plotting tutorial](tutorials/05_isoform_plots.ipynb) uses the bundled spatial section and a separate example with simulated replicates. Matplotlib and Seaborn are included with Allos. Use `.[scanpy]` to include spatial QC. Each function returns a figure.

| Function in `al.pl` | What it shows |
| --- | --- |
| `isoform_heatmap` | Pooled usage (PSI). Use `add_gex_band=True` only with full libraries. The strip averages gene counts per 10,000 within each group, excluding empty libraries. |
| `isoform_dotplot` | Colour shows pooled PSI. Area shows the percentage of all observations with individual PSI above `psi_threshold` (default 0.05). Observations with zero gene counts stay in the denominator. |
| `isoform_replicates` | One PSI per group and `replicate` label. Missing labels and combinations without gene counts yield no points. No statistical test is performed. |
| `isoform_stacked_bar` | Pooled PSI, with any remaining measured isoforms combined as Other. |
| `isoform_violin` | Per-observation counts including zeros, displayed on a log1p scale. The horizontal mark shows the arithmetic mean. A point denotes a constant value. |

Use `gene="Clta"` and `groupby="region"` to group by `obs["region"]`. Set `groups=` to choose their order or subset. The plots read `layers["counts"]` by default. Use `layer=` for another raw count layer.

PSI divides the sum of transcript counts by the sum of **all measured transcript counts for that gene** within the group. Unassigned reads are excluded. Zero gene counts give undefined PSI. The default shows up to two transcripts with the highest mean PSI values across covered groups, weighting groups equally. Use `top_n=None` for all or `transcripts=[...]` for exact IDs in your preferred order.

Models come from the attached GTF or `transcript_data=td`. Unmatched transcripts retain their counts and appear as IDs. Thin regions show exonic sequence outside the annotated CDS. Introns are compressed on a shared scale. Labels use 1-based inclusive genomic coordinates.

## 5. Isoform usage

**Draft for review.** `al.get.isoform_usage(adata, gene="Clta")` returns a new pandas DataFrame. It uses the same count summaries as the [five plots](tutorials/05_isoform_plots.ipynb). The calculation needs neither Matplotlib nor a GTF. It reads a named count layer (default `"counts"`) and leaves AnnData unchanged.

| Arguments | One row per transcript and… |
| --- | --- |
| `gene="Clta"` | Cell or spot, identified by `obs_name` |
| `gene="Clta", groupby="cell_type"` | Observed cell type |
| `gene="Clta", groupby="cell_type", replicate="sample"` | Observed cell type and sample pair |

The grouping columns keep their original names. Each row has `gene_symbol`, `transcript_id`, `transcript_count`, `gene_count` and `psi`. The gene total repeats for every transcript in a group. Use it once per group. PSI is a fraction between 0 and 1. Within each group, divide the summed transcript counts by the summed gene counts. For example, two cells with 1/2 and 0/8 give pooled PSI of 1/10. A measured zero for the transcript gives 0 when the gene is covered. With zero gene counts, PSI is undefined (`NaN`). Missing grouping labels and unobserved sample–group pairs have no rows.

By default the table keeps all measured transcripts in feature order. Pass `groups=` to restrict and order groups, `transcripts=` for exact IDs in your preferred order, or `top_n=2` for the plot default. Selection leaves the full gene total intact. When ranking is needed, covered groups contribute equally, before splitting by replicate. Without `groupby`, covered cells or spots contribute equally. Explicit IDs take precedence over `top_n`.

## 6. Gene counts

**Draft for review.** `al.get.gene_counts(adata)` replaces `get_sot_gene_matrix`. It returns a new AnnData with a sparse integer count matrix and an independent copy in `layers["counts"]`. Raw transcript counts come from `layer="counts"` by default. The input stays unchanged.

Gene names follow first appearance in the transcript matrix. Allos uses the symbol as the index when it identifies a single gene. If two genes share a symbol, their stable IDs become the index for those genes. Provide an ID for every transcript of a shared symbol. The same mapping resolves symbols and IDs in usage tables, plots and attached model queries. Where a single ID is known, a transcript without a model still contributes to the gene total. The output retains `var["gene_symbol"]` and, when available, `var["gene_id"]`. An empty ID means unknown.

The [spatial tutorial](tutorials/02_spatial_counts.ipynb) compares the two choices for *Myl6* across the CBS1 section.

| Call | Included counts | Total |
| --- | --- | ---: |
| `al.get.gene_counts(section)` | All ten measured transcripts, including eight without models | 9,719 |
| `al.get.gene_counts(section, include_unassigned=True)` | Those transcripts plus 2,071 molecules assigned only to the gene | 11,790 |

The second call requires gene-labelled counts in `obsm["unassigned"]`. Allos aligns DataFrame columns or the SiCeLoRe reader's `uns["unassigned_genes"]` by symbol or stable ID. A warning reports counts excluded for genes outside the current transcript matrix. IsoQuant sample summaries never enter gene counts. PSI always uses assigned counts.

The result copies `obs`, observation embeddings, spatial coordinates and `uns["spatial"]` when available. `uns["allos"]` records the feature type, source layer and unassigned count choice. Transcript models, the separate unassigned table and transcript-specific analysis results stay on the original object. Save the gene object with `gdata.write_h5ad("genes.h5ad")`.

## 7. Quality control

**Draft for review.** The [QC tutorial](tutorials/07_quality_control.ipynb) starts before cell annotation. Use `al.get.qc_summary(adata)` for the whole matrix or `al.get.qc_summary(adata, groupby="sample")` for one row per sample. Counts and distinct detections are pooled within each group. The assignment rate is the ratio of pooled counts. Median depth includes empty observations.

Use `obs_qc, tx_qc = al.pp.calculate_qc_metrics(adata)`. These two tables follow the original cell or spot and transcript indices. The default source is `layers["counts"]`. Use `layer="umi"` for a different raw count layer. QC uses the same gene assignments and transcript counts as gene totals and usage. It leaves all observations and features in place.

| Table | Columns | Meaning |
| --- | --- | --- |
| Observations | `total_counts`, `n_transcripts_by_counts`, `n_genes_by_counts` | Assigned counts, distinct detected transcript IDs and distinct detected genes per cell or spot |
| Observations | `n_genes_multi_isoform` | Genes with at least two detected transcripts in the same observation |
| Observations with gene-labelled unassigned counts | `unassigned_counts`, `pct_counts_assigned` | Counts assigned only to genes in this matrix and 100 × assigned / (assigned + unassigned). Empty observations have an undefined percentage (`NaN`). |
| Transcripts | `total_counts`, `n_cells_by_counts`, `mean_counts` | Sum, number of cells or spots with positive counts and mean across all observations including zeros |
| Transcripts | `gene_counts`, `pct_gene_counts` | All assigned counts for the parent gene and the transcript's share of that total on a 0–100 scale. Zero gene totals give an undefined percentage. |
| Transcripts with an attached GTF | `transcript_length`, `transcript_biotype` | Spliced length in bases and annotated biotype. Unmatched IDs have missing length and “No model”. A model without a biotype has “Unknown”. |

Set `inplace=True` to store these columns with the prefix `allos_` in `.obs` and `.var` before writing an H5AD. This preserves existing columns such as `obs["total_counts"]`. Rerun after subsetting or changing counts to refresh the stored summaries. The plots always read the selected count layer.

### Inspect the data

| Call in `al.pl` | Question |
| --- | --- |
| `qc_metrics(adata)` | How are counts and distinct detections distributed? The dashed mark is the median. |
| `qc_metrics(adata, axis="var", log=True)` | How many transcripts have low counts, few supporting cells or a small share of gene counts? Natural log1p spacing keeps ticks and medians in original units. The parent gene total occurs once per measured transcript. |
| `count_rank(adata, min_counts=5)` | How many cells or spots and what fraction of counts would a depth limit retain? Use `axis="var"` for transcripts. |
| `qc_scatter(adata)` | How does transcript detection change with assigned depth? Choose any two numeric QC columns on the same axis. Marginal histograms and Spearman correlation use the same finite pairs. |
| `qc_scatter(adata, min_counts=5, min_transcripts=3)` | How many observations meet both limits? Shading marks the excluded ranges. Counts use individual rows, even if a hexagon straddles the boundary. |
| `spatial_qc(adata, min_counts=5, min_transcripts=3)` | Are exclusions concentrated in a spatial domain? This uses full-resolution image coordinates in `obsm["spatial"]` with y increasing downwards. |
| `compare_qc(libraries, min_counts=2000)` | How do depth, complexity and retention vary between named libraries? |
| `isoforms_per_gene(adata)` | How many detected genes have one, two to three, four to five or at least six detected transcripts? The corresponding `al.get` table also keeps zero rows. |
| `transcript_biotypes(adata)` | What share of detected transcript IDs has each biotype or lacks a model? |
| `transcript_lengths(adata)` | How are spliced lengths distributed among detected models? Use `weight_by_counts=True` to weight by assigned counts. |
| `length_bias(adata, min_counts=10)` | How does a detection threshold change the length distribution relative to all measured models? Pass the full `transcript_data=td` to change the reference population. |

Spliced lengths come from the GTF. Exact transcript versions must match. A detected ID without a model stays in all count calculations and is excluded from length summaries. Model length and read length answer different questions. A length association alone cannot identify its cause.

Add `groupby="sample"` to `qc_metrics` for median, interquartile and 5th–95th percentile intervals. Add `kind="violin"` to see the distributions. For more than 10,000 observations in one violin, the density uses 10,000 equally spaced sample quantiles. The median and interquartile marks use all finite observations. With `stripplot=True`, a fixed random seed draws up to 1,500 points per group without changing the global random state.

### Compose a Scanpy figure

Pass a Matplotlib `ax` to a single histogram, violin or scatter. A standalone scatter includes marginal histograms. When embedded, the main panel occupies the supplied axes. Use `show=False` for the Axes or list of Axes, `show=True` to display and the default for a Figure. Numeric `color` columns use a continuous scale. Categorical colours follow `palette`, then the stored Scanpy category colours in `uns["{column}_colors"]`, then the Allos group colours.

```python
import matplotlib.pyplot as plt
import scanpy as sc

al.pp.calculate_qc_metrics(adata, inplace=True)
fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), layout="constrained")
al.pl.qc_scatter(adata, color="sample", ax=axes[0], show=False)
sc.pl.violin(adata, keys="allos_n_transcripts_by_counts", groupby="sample",
             ax=axes[1], stripplot=False, show=False)
```

The two panels share a colour mapping when `obs["sample"]` is categorical and `uns["sample_colors"]` is set in category order. Recompute the stored QC columns after changes to the count layer.

For `isoforms_per_gene`, `transcript_lengths` and `transcript_biotypes`, detection means at least `min_counts` assigned counts (default 1) **after pooling**. Use `groupby` to pool separately by sample or cell type and `groups` to select and order labels. Two cells expressing different transcripts of the same gene can give two pooled isoforms even when neither cell expresses both.

### Decide what to keep

Each filter reads the selected raw count layer, applies all specified limits inclusively to the same input and returns a new AnnData. No thresholds are applied by default. With `preview=True`, inspect a table with one column per rule (`pass_min_counts`, for example) and a single `keep` decision. Count failed rows once using `(~preview.keep).sum()`. An undefined percentage fails a requested percentage criterion. An empty selection can be previewed.

| Function in `al.pp` | Limits | Unit retained |
| --- | --- | --- |
| `filter_cells` | `min_counts`, `max_counts`, `min_genes`, `max_genes`, `min_transcripts`, `max_transcripts`, `min_pct_assigned` | Cells or spots |
| `filter_genes` | `min_counts`, `min_cells`, `min_isoforms` | Every measured transcript of each passing gene, including zero-count transcripts |
| `filter_transcripts` | `min_counts`, `min_cells`, `min_gene_counts`, `min_pct_gene` | Individual transcript IDs |

Use a whole-gene filter to preserve all measured isoforms for later PSI. The old `filter_transcripts_by_abundance` corresponds to `filter_transcripts(adata, min_pct_gene=1)` for a 1% pooled threshold. A transcript with high usage in a small group can fail this pooled rule. Inspect the preview and keep the original object for full-denominator analyses. After transcript removal, gene counts, PSI and assignment percentages describe the retained matrix. Counts removed by filtering are never reclassified as unassigned. Recheck spot or cell thresholds explicitly. Stored Allos QC columns are refreshed on the filtered copy. Revisit any external embeddings or other analysis results that depend on the previous feature set.

### Compare libraries

```python
libraries = {"s190": first, "s951": second}
rules = dict(min_counts=2000, min_transcripts=1000)
summary = al.get.compare_qc(libraries, **rules)
fig = al.pl.compare_qc(libraries, **rules)
```

Supply two or more transcript AnnData objects in display order or use `al.get.compare_qc(adata, groupby="sample", **rules)` and the matching `al.pl` call. The grouped version calculates observation metrics once and skips missing labels. Neither path pairs cells across libraries. Each dot marks the median including empty rows. The blue segment runs from the 25th to the 75th percentile. The track spans zero to the largest upper quartile in that column, with a minimum upper bound of one. The green bars use 0–100% and appear when you supply one or both thresholds. They show the fractions of observations and assigned counts retained using `al.pp.filter_cells(..., preview=True)`. The table also includes the measured panel size, percentage with no assigned counts, and pooled assignment rate when available. A missing denominator gives a missing rate.

Compare the same unit of observation, quantification method and feature panel. The function warns when transcript IDs or their gene assignments differ. A fixed cutoff may affect libraries unequally even when they have similar median counts. Review those differences before filtering. The example uses two E18 libraries. A seven-gene tissue panel cannot serve as a whole-transcriptome comparator.

### Compare gene counts

`al.get.compare_gene_counts(a, b)` pools the named raw layers of two transcript objects or outputs from `al.get.gene_counts`. It matches shared gene keys, checks known IDs and returns counts plus the mean and difference of log1p totals. `al.pl.compare_gene_counts(a, b, labels=("s190", "s951"))` shows correlation and a Bland–Altman plot for genes detected in either object. The difference is the second value minus the first. These are descriptive comparisons of raw totals. Different sample sizes and sequencing depths affect both panels. There is no implicit matching of cell barcodes.

Set `scale="cpm"` in both calls to divide each library's shared-gene counts by their sum and multiply by one million before applying the natural log1p transform. Both libraries need positive shared-gene totals. The table keeps the raw counts and adds `cpm_a` and `cpm_b`. The two plots use the same set of genes positive in at least one library. The solid line is the mean log difference and the dashed lines are the mean ± 1.96 sample standard deviations. These are descriptive limits. CPM adjusts the total mass on the shared panel. It cannot equalise cell composition, detection probability or sequencing saturation.

### Plotting references

The optional spatial map uses [Scanpy](https://doi.org/10.1186/s13059-017-1382-0) (Wolf, Angerer and Theis, 2018), specifically `sc.pl.embedding` with an observation-only AnnData. QC violins use [Seaborn](https://doi.org/10.21105/joss.03021) (Waskom, 2021). Plots return Matplotlib figures by default. The calculation and filtering functions do not import a plotting library.

## 8. Concatenation

**Draft for review.** [Combine two E18 libraries](tutorials/08_concatenation.ipynb) with the same count units and reference. This replaces the original `iso_concat` workflow. Allos uses [anndata.concat](https://anndata.readthedocs.io/en/stable/generated/anndata.concat.html) ([Virshup et al., 2024](https://doi.org/10.21105/joss.04371)) to stack observations by exact transcript ID. The adapter handles Allos counts, barcodes, genes and structural annotations.

```python
libraries = {key: al.datasets.mouse_e18(key) for key in ("s190", "s951")}
joined = al.concat(libraries)
present = joined.varm["allos_measured"]
print(present.sum())
shared = al.concat(libraries, join="inner")
al.pl.compare_qc(shared, groupby="sample", min_counts=5)
```

| Join | Transcript IDs | Assigned counts | Interpretation |
| --- | ---: | ---: | --- |
| `outer` (default) | 34 | 19,632 | Keeps the union. Seven IDs occur only in s951. |
| `inner` | 27 | 19,597 | Keeps IDs in both inputs. Removing 35 counts changes some gene totals. |

Both joins retain 1,141 cells, including seven with zero counts on this small panel. Thirteen barcode sequences recur. The library key sets `obs["sample"]` and the observation suffix. Use `label="library"` to preserve an existing sample column, or `index_unique=None` when original IDs are already unique. Allos preserves `obs["barcode"]` or records the original observation names there. Pass all original libraries together in a single mapping.

**Before comparing usage**, check `present.loc[joined.var["gene_symbol"].eq("Myl6")]`. A false flag means the source matrix lacked that column. The padded zero in the joined matrix cannot establish absence of expression. Usage includes all retained columns of that gene and warns about missing input IDs. For *Myl6* the shared panel removes four counts from s951. Every *Clta* ID is shared. The flags capture the contents of the input files. Assay sensitivity needs to be assessed separately.

**What travels with the counts.** The selected layer (default `counts`) becomes independent sparse raw copies in `X` and `layers["counts"]`. The inputs stay unchanged. Allos retains observation columns, gene assignments, compatible partial GTF annotations and aligned unassigned counts. Stored Allos QC is recalculated when present. Conflicting gene assignments or GTF references raise an error. Supply unassigned counts for every library or omit them from all. Spatial coordinates need matching dimensions across all inputs. Keep each section separate for mapping because their coordinates can overlap.

Recompute other analysis results on the new count matrix. Other layers, embeddings, graphs, custom feature annotations and library-specific settings are left out. Save with `joined.write_h5ad(path)` and reload with `anndata.read_h5ad(path)`. The source membership table and GTF models follow transcript slicing.

## 9. Coordinate plots

**Draft for review.** [Tutorial 09](tutorials/09_coordinate_plots.ipynb) maps single cells and spatial spots. The `[scanpy]` extra supplies [Scanpy](https://doi.org/10.1186/s13059-017-1382-0). Both functions call `sc.pl.embedding` on an isolated AnnData with only coordinates and a value column. They leave the source metadata, count layer and working matrix untouched.

```python
models = al.io.read_gtf(al.datasets.mouse_gtf())
spots = al.datasets.mouse_spatial(full_section=True)
cells = al.datasets.mouse_e18("umap")
fig = al.pl.isoform_embedding(spots, "Clta", basis="spatial", metric="psi",
                              min_gene_counts=3, transcript_data=models, layout="above")
fig = al.pl.isoform_density(cells, "Clta", top_n=2, transcript_data=models, layout="left")
```

**Selecting transcripts.** All seven isoform plots use the same ranking as `al.get.isoform_usage(..., top_n=2)`. Without grouping, covered observations have equal weight. On a coordinate plot, `groupby="sample"` ranks by the mean pooled PSI across covered samples while still plotting individual observations. Increasing a positive `top_n` preserves the ranking even when it reaches the number of measured transcripts. Ties follow feature order. `top_n=None` restores feature order for all IDs. Explicit `transcripts` override the ranking. Supply identical versioned IDs for the same panels in two experiments.

**Reading the maps.** The header gives the gene and the span of displayed models. The labelled length of each model is the sum of exon lengths. A single compressed genomic scale, colour scale, point size and coordinate extent are shared across transcripts. Below each model, the count total and detection fraction refer to observations with a plotted value. The percentage reports how often the transcript was detected. PSI reports its share of the gene counts within each cell or spot. The grey key marks missing estimates. Observed zeros keep their own colour. An unmatched transcript retains its map. Use attached annotations or pass a separate `transcript_data`. Use `show_transcripts=False` for IDs without models.

| Call | Colour meaning |
| --- | --- |
| `isoform_embedding(..., metric="counts")` | Assigned raw transcript counts, the default. Ticks show original values at log1p spacing. |
| `metric="detection"` | Any positive transcript count. A zero indicates no detection. |
| `metric="cp10k"` | Counts divided by total assigned counts per observation, multiplied by 10,000. Empty libraries are grey. Use a full matrix for this measure. |
| `metric="psi"` | Fraction of the gene's assigned counts belonging to this transcript. Values below the inclusive gene coverage limit (default one count) are unavailable. |
| `isoform_density(...)` | Relative concentration of a transcript over the coordinates. Each nonempty transcript contributes unit mass. All maps share the largest displayed density as their scale maximum. |

For a joined object, the source panel flags distinguish unmeasured IDs from observed zeros. A missing transcript has no count estimate in that source. PSI maps also mask observations from sources missing any sibling ID, since the denominator would be incomplete. The raw `isoform_usage` table retains the padded matrix counts and warns about incomplete panels. Inspect the mask before comparing groups.

**Coordinates and layout.** Set `basis="spatial"` for image coordinates with y increasing downwards. Select one tissue section at a time. The default `basis="umap"` uses the existing embedding. For any basis, Allos checks the exact key first, then its `X_` form, and uses the first two dimensions. Above each map is the default position for transcript models. Use `layout="left"` for aligned rows. For one panel without structures pass `top_n=1, ax=ax, show=False`. Otherwise the default return is a Matplotlib Figure. `show=False` returns the map axes. Save with `svg.fonttype="none"` for editable text.

**Density and support.** Each observation contributes one Gaussian weighted linearly by its raw transcript count. This corrects the older `wkde2d` implementation, which applied the weight on both axes. The default bandwidth is the root mean square of the coordinate standard deviations times the number of observations raised to −1/6. Supply `bandwidth` in coordinate units or scale the bandwidth with `adjust`. Up to 512 observations use direct sums. Larger maps use a grid with ten intervals per bandwidth and bilinear interpolation. Density is sampled at the observed coordinates. A high value can reflect local cell density as well as transcript abundance. Use the unsmoothed PSI map for usage.

## 10. Read evidence

**Draft for review.** [Tutorial 10](tutorials/10_read_evidence.ipynb) compares *Myl6* coverage with individual reads across eight cell types. Both functions use [Trackplot](https://doi.org/10.1371/journal.pcbi.1011477) (Zhang et al., 2023) for genomic tracks. Allos matches barcodes, counts aligned bases and junctions with pysam, and draws the labelled arcs. Trackplot is required. The former `[plot]` and `[fasta]` extras remain accepted for compatibility.

For a single library, pass the matching indexed BAM alongside the annotated transcript AnnData.

```python
opts = dict(bam="s190.bam", groupby="cell_type", barcode_key="barcode")
depth = al.pl.coverage(adata, "Myl6", **opts)
reads = al.pl.read_structures(adata, "Myl6", **opts)
```

**Matching cells.** The BAM tag (`barcode_tag="CB"`) must match the observation index or the specified `barcode_key` column exactly, including suffixes. Barcodes must be unique within each library. For concatenated objects, [map samples to BAMs](#15-bam-and-bigwig-processing). Use `groups` to select and order cell types, or omit `groupby` to pool matched cells. The bundled BAM uses aliases such as `cell000`, so use its accompanying table and `transcript_data=al.io.read_gtf(al.datasets.mouse_gtf())`.

**Reading the tracks.** Both views default to primary mapped alignments without duplicate or QC-failure flags and with mapping quality at least `min_mapq` (default zero). They count reads without UMI deduplication. The window can include overlapping genes. Use the same assembly and contig names for annotation and BAM.

| View | What is counted |
| --- | --- |
| `coverage` | Depth per reference base from aligned blocks (CIGAR `M`, `=`, `X`). Arc labels give the number of reads spanning a junction (CIGAR `N`). Deletions leave gaps. Set `show_junctions=False` for depth alone. |
| `read_structures` | One row per displayed alignment. A reproducible sample of up to `max_reads=50` reads per group keeps dense loci legible. Change `random_state` to resample or use `max_reads=None` for all rows. Sampling never changes coverage. |

**Reference models.** With AnnData, the default `top_n=2` uses the same usage ranking as the [coordinate plots](#9-coordinate-plots), calculated from `layers["counts"]` unless you name another `layer`. With a barcode-indexed DataFrame and separate GTF models, selection follows annotation order. Set `top_n=None` for all models or `transcripts=[...]` for exact IDs in display order. Model selection leaves the read evidence unchanged. The BAM stays external to the H5AD.

**Display.** The ruler shows one-based genomic coordinates with compressed introns. Use `intron_scale=1` for genomic spacing and `padding` to change the 60 flanking bases on each side. Where arc labels would overlap, the better-supported junction takes priority. Each call returns a Matplotlib Figure by default. Use `show=False` for the axes or `show=True` to display the figure.

## 11. Metadata transfer

**Draft for review.** [Tutorial 11](tutorials/11_metadata_transfer.ipynb) transfers a sample annotation and a UMAP to the two E18 libraries. The [tests](../tests/test_transfer.py) cover shuffled rows, repeated barcodes and saved results.

**Target first.** The legacy `transfer_obs(source, target)` cleared the target observation table. In `al.pp.transfer_obs(target, source, ...)`, name the fields to copy. The function updates the target in place and returns a Boolean array in target order. It leaves the source, count layers and feature annotations alone.

```python
keys = ["sample", "barcode"]
matched = al.pp.transfer_obs(lr, sr, on=keys, columns=["cell_type", "donor"], obsm="X_umap")
mapped = lr[matched].copy()
```

- **Matching.** Omit `on` for exact `obs_names`. Otherwise supply one shared observation column or a list of columns. Keys must be unique, complete and nonblank on both sides. Barcode suffixes are retained. The source can include extra cells.
- **Missing cells.** A partial match warns and fills unmatched rows with missing values. Use the returned mask to distinguish unmatched cells from matched cells with missing labels. No shared cells raises an error.
- **Embeddings.** Pass one or more exact `obsm` keys to copy every component. For coordinates alone, use `al.pp.transfer_obsm(lr, sr, key="X_umap", on=keys)`. Coordinates are copied from the original analysis. Neighbour graphs, colour palettes and images stay with the source.
- **Existing fields.** Use `overwrite=True` to replace a requested field, including its unmatched rows. Matching keys, the concatenation label, Allos QC fields and count tables are protected. Copy a target view before editing it.

## 12. Exon and junction counts

**Draft for review.** [Tutorial 12](tutorials/12_feature_counts.ipynb) follows a shared *Clta* exon into two different splice junctions, counts *Myl6* reads and imports a synthetic SiCeLoRe file.

| Question | Call | Source and unit |
| --- | --- | --- |
| Which assigned transcripts contain this exon? | `al.get.project_counts(adata, "exon", gene="Clta")` | `transcript` · `assignment` |
| Which assignments imply this junction? | `al.get.project_counts(adata, "junction", gene="Clta")` | `transcript` · `assignment` |
| Which junctions do alignments cross? | `al.io.read_bam_junctions("sample.bam", adata, "Clta", barcode_key="barcode")` | `bam` · `read` |
| Which junctions did SiCeLoRe report? | `al.io.read_sicelore_junctions("sample_juncmatrix.txt.gz", sample="s1")` | `sicelore` · `umi` |

### Shared layout

Each call returns a separate observations × features AnnData. Use `.layers["counts"]` for raw counts and `.X` as an independent working copy. Store each with `.write_h5ad()` and reload with `anndata.read_h5ad()`. The input stays unchanged. Projection and BAM results copy observation annotations, embeddings and spatial coordinates. The original transcript matrix remains the input to transcript QC, gene totals, concatenation and isoform usage.

- `.var` records `gene_symbol`, `start` and `end`. Intervals are zero-based and end-exclusive on both strands. A junction spans the skipped intron. Where available, `chrom`, `strand` and `gene_id` describe the reference locus.
- `.var_names` uses `GENE:START-END` with normalised boundaries. Shared symbols need distinct stable IDs. Before matching feature names, verify feature type, assembly, gene identity and coordinate convention. A symbol alone cannot distinguish every locus.
- `.uns["allos"]` records `feature_type`, `source`, `unit` and `coordinates`. Keep the three sources separate. Summing features can count one assignment, alignment or UMI multiple times.

### Projection from transcript counts

Attach the GTF once with `al.pp.annotate_transcripts`. Specify a symbol or stable ID, or omit `gene` for all modelled transcripts. Each count from the named layer (default `counts`) contributes once to every exact exon and every positive gap between consecutive exons in that model. Exons with distinct endpoints stay separate. A single-exon transcript contributes no junction. Counts do not establish read coverage or exon skipping.

The sparse Boolean matrix in `.varm["transcript_membership"]` links features to the column order in `.uns["allos"]["transcript_ids"]`. The number of contributing models is in `.var["n_transcripts"]`. To inspect one transcript directly, use `al.get.transcripts(adata).arrays(transcript_id)` and select `"exons"` or `"junctions"`.

A partial GTF raises a warning. The result records the excluded `n_unmodelled_transcripts` and `n_unmodelled_counts` for the selection at projection time. Gene-level unassigned counts stay separate. If the input came from `al.concat`, a feature is marked complete in `.varm["allos_measured"]` for a library only when the library measured every contributing model. A partial sum can still be positive.

### Junctions from a BAM

Use one indexed BAM per library. For transcript AnnData the window spans the measured models for the selected gene. To use all GTF models, pass the barcode-indexed observation table and `transcript_data=td`. With either input, both boundaries of each observed intron must fall inside the window. An unspliced locus can return zero columns. With eligible reads but no matching barcodes across the query, Allos raises an error. When another library matches, the unmatched library contributes zero reads and emits a warning.

The [coverage rules](#10-read-evidence) apply. Compare to `al.pl.coverage(..., padding=0)` with the same barcode, SAM flag and mapping-quality options. This reader counts filtered alignments at exact CIGAR `N` positions without UMI deduplication. Gene symbol and strand identify the queried locus. Reads from overlapping genes can contribute. `.var["annotated"]` reports an exact junction match in the selected models. An unmatched site alone cannot establish a novel isoform.

### SiCeLoRe junction matrices

Use the tab-separated `juncmatrix` file with `junctionId` followed by cell barcodes. The reader accepts gzip, preserves barcode order and validates whole counts in bounded blocks. Use `gene_symbols={stable_id: symbol}` for prefixes that are stable gene IDs. The original label is saved in `.var["junction_id"]`. The file supplies no chromosome or strand.

SiCeLoRe reports [distinct UMIs per cell and junction](https://github.com/ucagenomix/sicelore/blob/793db90c3d16fef31d8ad3f34792c595beff938a/src/main/java/org/ipmc/sicelore/utils/Matrix.java#L122-L145). Its [reference matching](https://github.com/ucagenomix/sicelore/blob/793db90c3d16fef31d8ad3f34792c595beff938a/src/main/java/org/ipmc/sicelore/utils/MoleculeDataset.java#L578-L606) can tolerate nearby splice sites. The [flanking exonic bases](https://github.com/ucagenomix/sicelore/blob/793db90c3d16fef31d8ad3f34792c595beff938a/src/main/java/org/ipmc/sicelore/utils/TranscriptRecord.java#L120-L154) `A-B` become the intron `[A, B-1)`. For example, `Myl6:128491033-128491720` becomes `Myl6:128491033-128491719`. Allos applies the conversion once. Do not pass an already converted table or a pooled `nbUmis` metrics file.

## 13. Pseudobulk and SwitchSearch

**Draft for review.** [Run the tutorial](tutorials/13_switch_search.ipynb) to compare raw and aggregated results, inspect a *Pkm* switch in one E18 library and compare neurons with glia in [eight mice](counts.md#visual-cortex-across-eight-mice).

### Sum once and reuse the result

```python
pb = al.get.pseudobulk(adata, groupby="cell_type", replicate="donor")
print(pb.obs[["cell_type", "donor", "psbulk_cells", "psbulk_counts"]])
al.pl.isoform_heatmap(pb, "Myl6", groupby="cell_type")
al.pl.isoform_replicates(pb, "Myl6", groupby="cell_type", replicate="donor")
pb.write_h5ad("by_donor.h5ad")
```

Omit `replicate` for one row per group. Include it to keep one row per observed group and donor. Use `groups` to select and order labels. Missing group labels are excluded. Selected rows need complete replicate labels. To retain a sample property such as batch, use `covariates=["batch"]`. Allos checks that it is present and constant within each row. Grouping by cell type and donor would combine different conditions from the same donor. For paired conditions, first subset to one cell type, then group by condition and donor.

The input stays unchanged. Allos sums a named count layer, using `"counts"` by default, into independent integer CSR matrices in `.X` and `.layers["counts"]`. The output keeps feature IDs, attached models, feature units, input panel flags and separate unassigned counts. Cell embeddings, graphs and individual barcodes are omitted. An observed sample with zero counts stays in the object. An absent sample has no row.

The QC columns count original cells or spots and total feature counts. This follows the sample-by-group design of [decoupler](https://decoupler.scverse.org/en/latest/api/generated/decoupler.pp.pseudobulk.html) ([Badia-i-Mompel et al., 2022](https://doi.org/10.1093/bioadv/vbac016)). Allos uses its own sparse sums and omits the cell detection layer. For exon and junction matrices one molecule can contribute to multiple columns, so the feature sum can exceed the molecule count.

Heatmaps, stacked bars and replicate plots use the same sums. Dot sizes, violins and mean per-cell CP10k require the original cells or spots. For one gene the plots sum only its columns. For repeated plots across genes the saved matrix avoids revisiting the cells.

For a low-memory workflow, pool each original library with the same grouping keys and source layer, then join the profiles with `al.concat`. Original cell counts survive the join. Allos recalculates `psbulk_counts` on the retained transcripts and rejects mixtures of cells and pooled rows. Pooling drops derived Allos count QC from `.var` because those values can describe a different set of cells. H5AD retains group and condition order. Give `groups` explicitly when direction matters.

### Choose the experimental unit

```python
screen = al.tl.switch_search(pb, groupby="cell_type", method="pooled")
tx = al.tl.switch_search(
    pb, groupby="cell_type", method="pseudobulk", replicate="donor",
    paired=True, level="transcript"
)
print(tx[["gene_symbol", "transcript_id", "group_1", "group_2", "n_pairs",
          "delta_psi", "replicate_delta_psi", "p_value_adj"]].head())
```

Both methods accept the original transcript AnnData or saved counts. Use raw transcript counts. Gene totals, exon counts and junction counts cannot substitute for them. A gene needs counts on both sides and at least two individually supported transcripts. Allos ignores IDs unmeasured by every contributing library and skips a gene if any of its IDs are measured in only some contributing libraries. This distinction survives pooling through the intersection and union flags in `.varm["allos_measured"]` and `.varm["allos_measured_any"]`. Older pooled files that only record an intersection receive the conservative check.

**Pooled screen.** Each transcript needs `min_counts=30` across both groups **combined**. This changes the earlier rule that required 30 on either side, which could select for large differences at low depth. The test combines the remaining counts into one residual column when nonzero. Allos uses Pearson χ² unless any expected count is below five or the larger gene total exceeds twice the smaller. In those cases it uses two-sided Fisher for two columns or fixed-margin Monte Carlo for wider tables. The twofold guard is a heuristic for imbalanced depth. This exploratory screen cannot estimate donor variation.

The Monte Carlo stream depends on `seed` (default 0), group labels and stable transcript IDs. Reordering transcripts or reversing the contrast preserves the simulated p-value. With `n_sim=2000`, its minimum is 1/2001. Increase the draws for finer resolution before adjusting many tests.

**Replicate model.** Install `allos[switch]` to fit [edgePython](https://doi.org/10.64898/2026.02.16.706223) quasi-likelihood `diff_splice`. Use a donor or another biological replicate identifier. Supply covariates to the test for model adjustment. Passing them only to the aggregation step retains their values.

1. Drop empty profiles and profiles below `min_cells=10` original observations. By default, `paired=None` uses complete pairs if any donor IDs overlap and an independent design otherwise. Specify `paired=True` to require matching IDs or `False` for disjoint samples.
2. Check coverage per gene. A profile needs `min_gene_counts=1` count across fitted transcripts by default. Raise this for a stricter per-profile requirement. Each fitted transcript needs `min_counts=10` across the covered profiles and at least 1% of their full gene total. Allos rechecks coverage after removing weak transcripts. Both groups need `min_replicates=2` covered samples. For paired designs these must be the same donors on both sides.
3. Fit each gene on its covered profiles, using complete pairs for paired comparisons. Genes with the same set of profiles share one fit. Other eligible genes covered throughout that subset contribute to variance estimation. Many distinct patterns can make sparse datasets slower. A confounded full design raises an error. If a valid design becomes non-estimable on a subset, Allos warns and skips the affected genes.

When the proportions of all fitted transcripts of a gene are identical across its covered profiles, Allos reports `test="constant_usage"` and assigns p = 1 to the gene and fitted transcripts. This protects against zero residual variance producing an infinite F statistic. The gene stays in the multiple-testing correction. Other non-finite F statistics raise an error.

### Read the result

The default DataFrame has one row per tested gene and group pair. All pairs of observed labels are compared, in category or first-seen order. Pass `groups=["A", "B"]` for a single ordered contrast. The Benjamini–Hochberg correction covers all eligible gene contrasts in that call. Filter the returned rows afterwards to preserve the same correction.

Both PSI summaries use all measured transcripts in each gene denominator, including minor isoforms. Each difference is group 1 minus group 2. Multiply by 100 for percentage points.

| Transcript columns | Meaning |
| --- | --- |
| `psi_1`, `psi_2`, `delta_psi` | Sum counts across retained profiles before dividing. Deep profiles have more weight. A donor with counts on only one side of this gene still contributes to that side. |
| `replicate_psi_1`, `replicate_psi_2`, `replicate_delta_psi` | Available with the replicate model. Average profile PSI with equal weights over the gene's covered replicates. For paired designs, the difference equals the mean within-donor difference over jointly covered pairs. |

These are descriptive effects. One model supplies the p-values. Covariates enter the fit and leave both descriptive summaries unchanged.

- `level="transcript"` includes all measured isoforms of each tested gene. The gene's `p_value` and `p_value_adj` repeat. Only the donor model supplies `transcript_p_value` and its separate adjustment across fitted transcripts. Unfitted transcripts have missing transcript p-values.
- `n_replicates_1/2` count retained profiles in the design. `n_covered_1/2` count covered profiles on each side for that gene. `n_pairs` counts jointly covered donors and is missing for independent groups. The result's `.attrs["skipped_coverage"]` and `.attrs["skipped_design"]` list (group 1, group 2, number skipped) for affected contrasts.
- `delta_pi` takes the larger of the sum of the two largest increases and the sum of the two largest decreases in magnitude. A single shift in one direction contributes on its own. `dominance_switch` requires different, unique leaders that passed the individual support threshold. The donor model also returns `replicate_delta_pi`, `replicate_dominance_switch` and the corresponding leaders from equal-replicate PSI.
- `gene_symbol` holds the readable name. Allos retains `gene_id` when available and exact versioned `transcript_id` values. No GTF is needed for either test.

The [aggregation](../tests/test_pseudobulk.py), [concatenation](../tests/test_concat_pseudobulk.py), [pooled](../tests/test_switch_search.py) and [donor](../tests/test_switch_pseudobulk.py) tests cover reuse, denominators, panel membership and model alignment.

### Simulation checks

Run `python scripts/check_switch_search.py --runs 250` with `allos[switch]` installed. This [diagnostic](../scripts/check_switch_search.py) checks pooled and replicate ΔPSI against direct calculations and verifies the gene-level Benjamini–Hochberg correction. Each simulation has 150 two-transcript genes and six samples per group. Gene totals are Poisson given sequencing depth. Transcript proportions vary across donors on the logit scale. A paired simulation shares the donor effect across groups. An independent simulation draws distinct donors.

With edgePython 0.5.1 and no true switches, at least one adjusted p-value was ≤ 0.05 in **7 of 250 paired studies** and **52 of 250 independent studies**. In the independent design those 52 studies contained 77 false discoveries across 37,500 gene tests. This is a warning about false discovery control under this simulation. The result depends on the data-generating process. Treat independent-group results as exploratory pending further calibration. Neither the model nor the threshold was tuned to this benchmark.

The positive control planted 30 large changes per study over 48 runs. All 1,440 were detected in each design. This measures sensitivity for those simulated effects only.

### SwitchSearch plots

**Draft for review.** [Tutorial 20](tutorials/20_switch_plots.ipynb) starts with complete transcript results for each SiT section. Pass one original call at a time, keeping all eligible genes. Choosing a pair or displaying fewer labels leaves the original BH adjustment unchanged.

| Question | Call | Interpretation |
| --- | --- | --- |
| How many genes pass each comparison? | `al.pl.switch_matrix(tx)` | Use `stat="leaders"` for hits with a supported change of leader, `"tested"` for denominators or `"fraction"` for the proportion passing. |
| How large and well supported are the changes? | `al.pl.switch_volcano(tx, pairs=[("A", "B"), ("A", "C")])` | Each point is one gene. The axes share scales across panels. Triangles indicate capped values, including numerical zeros. |
| Which transcript shifted, and from what starting fraction? | `al.pl.switch_effects(tx, pair=("A", "B"))` | One tested transcript per gene, ranked by absolute PSI shift within that gene. The gene q-value applies to the whole test. |
| Does the same transcript shift in two sections? | `al.pl.switch_concordance(first, second, pair=("A", "B"))` | Match measured transcript sets, then select the jointly tested transcript with the largest absolute shift in either result. Both axes use pooled PSI, including when comparing two pseudobulk analyses. |
| How similar are the overall profiles? | `al.pl.isoform_similarity(adata, "region")` | Spearman correlation of mean cell or spot PSI across transcripts with coverage in both groups. Use the original observations. This is a separate descriptive analysis. |

`al.get.switch_matrix` and `al.get.isoform_similarity` return symmetric DataFrames. A dash in a switch matrix indicates no eligible tests. A zero in the hit matrix means genes were tested and none passed the chosen threshold. After CSV export, supply `groups` to restore the full group order including missing pairs. For side-by-side matrices, pass a mapping of panel names to result tables. Each table retains its own adjustment.

For both gene and transcript output, one gene contributes at most one hit per pair. By default require adjusted p ≤ 0.05 and Δπ ≥ 0.10. Report both thresholds alongside exported figures. Pseudobulk plots use equal-replicate means by default. Switching to `effect="pooled"` changes the weighting for effect size and leadership and keeps the model and p-values.

Request `level="transcript"` for effects, concordance and signed volcanoes. Positive ΔPSI means higher usage in the first group. For `signed=True`, the volcano orients gene Δπ using the largest absolute tested transcript shift, with ties resolved by transcript ID. In a two-transcript gene the two shifts are complementary, so the sign depends on which transcript represents the gene. Use the PSI endpoints to interpret the direction. Spatial agreement across adjacent sections is descriptive.

## 13b. Transcript differences

**Draft for review.** [Tutorial 23](tutorials/23_transcript_events.ipynb) applies the same model selection to event tables, diagrams, embeddings and tissue maps.

| Goal | Call |
| --- | --- |
| Compare the two highest-usage transcripts | `al.get.transcript_events(adata, "Pkm", "cell_type")` |
| Compare a specified pair from a standalone GTF | `al.get.transcript_events(td, "Myl6", transcripts=[first, second])` |
| Inspect the actual exonic differences | `al.pl.transcripts(td, "Myl6", highlight=True)` |
| Colour only mutually exclusive exons | `al.pl.isoform_heatmap(adata, "Pkm", "cell_type", highlight="MXE")` |
| Interpret gene-level hits | `al.get.switch_events(adata, tx, min_delta=0.15)` |

### What is compared

The event approach draws on Robert Wang’s [FindAltTSEvents](https://github.com/Xinglab/TEQUILA-seq/blob/d3fc723701cb2a3d43de8b9a5bda87693808112c/scripts/FindAltTSEvents.py) from the Xing Lab. The implementation uses the existing Allos pairwise classifier in [diu_events.py](../legacy/allos/diu_events.py). Each model follows its annotated exons in transcription order. A bubble starts where the two paths diverge and ends at their next shared boundary of the same type. The classifier uses only those two paths and keeps their original terminal coordinates. Alternative routes combining junctions across transcripts are excluded.

The returned DataFrame has one row per local difference per pair. Coordinates are zero-based, half-open. `start` and `end` bound the comparison. `regions` gives the precise exonic intervals that differ. `junctions_a` and `junctions_b` list the contributing introns. Identical exon chains give an empty table even when the CDS annotations differ. An event ID is independent of transcript order and local to the same genome reference. Use the same assembly and annotation when matching tables.

| Code | Structural interpretation |
| --- | --- |
| SE, RI | Cassette exon or retained intron |
| A5SS, A3SS | Alternative donor or acceptor, respecting strand |
| MXE | Non-overlapping internal alternatives in this pair |
| AFE, ALE | Distinct first or last exons |
| TSS, TES | Overlapping terminal exons with different 5′ or 3′ boundaries |
| COMPLEX | Paths outside the simple categories |

MXE describes a pair. A third annotated isoform may contain both exons. An annotated boundary difference alone cannot establish initiation, polyadenylation or an experimentally supported UTR change. A different stop codon can change the UTR while leaving the RNA sequence in both molecules. To examine evidence, inspect the aligned blocks and junctions in the matching BAM and check end support separately.

### Spacing and highlighting

All grouped isoform plots, both map layouts and `al.pl.transcripts` share the same exon axis. Use the same `groupby`, `groups`, `transcripts` or `top_n` across views. With counts the default is the top two by mean usage over covered groups or observations. A standalone GTF uses annotation order. Set `top_n=None` for every pair. Pairwise tables grow quadratically with transcript count.

Full colour remains the default. `highlight=True` mutes sequence present in every displayed model. End extensions receive a lighter tint if a separate internal change is present. An explicit event code gives only that event full emphasis. At least two selected models with annotation are required for highlighting. Each colour marks a location where the selected models differ. Shading over aligned reads identifies the reference interval to inspect and conveys no extra read support.

`intron_scale="auto"` assigns space according to the typical local exon size, reserves room for tiny intervals and limits the space occupied by long gaps. A terminal extension gets less space when an internal change competes with it. These widths are schematic. A numeric scale from just above zero to one compresses shared introns by that factor and preserves relative exonic lengths. Use 1 for genomic distance. Coverage and read structures retain their historical default of 0.3. Their locus includes all measured models, and the same transform applies to every track. All counts and event coordinates are computed before display scaling.

### Link a switch to its candidate events

Use the full `level="transcript"` output from one SwitchSearch call and the corresponding input feature panel. The default threshold is an adjusted gene P value ≤ 0.05 and Δπ ≥ 0.10. Pooling uses aggregate PSI, while pseudobulk defaults to mean replicate PSI. `effect="pooled"` selects pooled effects for a pseudobulk test. A gain means higher usage in the second group, so its original first-minus-second ΔPSI is negative.

Each increase is matched to decreases in proportion to their size. The smaller total after filtering limits the mass allocated. Each pair splits its share equally over its local differences. Contributions below `min_delta_psi=0.01` can leave a REMAINDER. Missing models and identical exon chains are UNRESOLVED. Inspect `status` for the reason. Sum `event_weight + unassigned_weight` once across the rows of a gene and contrast to recover the total shift, half the sum of absolute changes. This can exceed Δπ. Pair masses repeat across event rows. The allocation is descriptive, and `source_gene_fdr` refers only to the original gene test. Display emphasis has no effect on this calculation.

## 14. Protein annotations

**Draft for review.** [Tutorial 25](tutorials/25_protein_annotations.ipynb) starts with existing GTF models. It compares two *Bin1* proteins, checks *Myl6* and *Pkm* residue changes and recovers the records after saving H5AD. The feature store reads the original Allos `allos.protein_data` v1 JSON files. No extra package or online provider is needed for annotation or plotting.

| Task | Call |
| --- | --- |
| Inspect a coding model | `al.get.proteins(adata, "Myl6")` or `al.get.proteins(td, "Myl6")` |
| Read an existing record | `ref = al.ProteinAnnotations.load("reference.protein.json")` |
| Attach it to the measured transcripts | `al.pp.annotate_proteins(adata, ref, taxon_id=10090)` |
| See accepted features plus candidates | `al.get.protein_features(adata, "Myl6", include_candidates=True)` |
| Map the first variable codon | `td.protein_to_genome("ENSMUST00000164181.1", 143, 143)` |
| Plot RNA and protein tracks | `al.pl.proteins(adata, "Myl6", "cell_type", top_n=2, include_candidates=True)` |
| Recover the complete evidence for selected rows | `ref = al.ProteinAnnotations.from_adata(adata[:, ids])` |
| Write a new snapshot | `ref.save("reviewed.protein.json")` |

### Reference identity

A gene symbol or stable gene ID selects a locus. Feature transfer requires an exact transcript ID, a matching symbol, matching taxon, compatible coding length and exact protein ID. Ensembl versions in separate GTF fields are retained. For objects created before this change, reattach the versioned GTF if the saved ID lacks its suffix. An explicitly supplied taxon ID declares the sample organism. Use 10090 for mouse or 9606 for human. Allos checks the declaration against the records and against `adata.uns["taxon_id"]` when present. It cannot infer species from a gene symbol.

`identity="protein_id"` means Allos checked IDs and length. To also compare the full CDS translation with the supplied protein sequence, pass `reference_fasta="genome.fa"` when attaching. This requires a matching genome assembly and chromosome names. Allos uses pysam and the existing standard-code translator. A successful comparison sets `identity="sequence"`. This check is required when the GTF omits the protein ID. A conflicting ID raises even with a FASTA. Special translation codes, programmed recoding and novel ORF prediction are outside this method.

In a GTF, `aa_length` counts complete codons in spliced coding sequence, excluding an annotated terminal stop. A CDS with a leading phase or trailing partial codon is marked `partial_cds`. Internal phases check the reading frame. Only the initial phase removes leading bases. Some partial GENCODE translations include an extra leading X for an incomplete codon. Allos rejects a length mismatch here because accepting it would shift every subsequent residue position. Missing models, missing coding annotation, unknown initial phase and inconsistent coding paths have separate statuses and no inferred length. A model without an annotated CDS provides no evidence about translation.

Residue positions are **one-based and inclusive**. Genomic intervals are **zero-based and half-open** and follow translation order. On the minus strand the first block has the highest coordinates. A codon crossing a splice junction maps to two blocks. A protein interval can have many blocks. Never include the intervening introns when counting coding bases.

### Adding and reviewing an assertion

Start with `al.ProteinAnnotations()`. Each registered protein needs its exact sequence without a terminal stop, taxon ID, name, gene symbol and versioned source. The example below uses records you supply. A source must identify the URI, title, version and exact location within that source. Record the sequence digest from the reference used to define the feature. Validate identity before reusing positions from a different source.

```python
ref = al.ProteinAnnotations()
ref.add_protein(
    protein_id, sequence, name=protein_name, gene_name=gene_symbol,
    transcript_ids=[transcript_id], taxon_id=taxon_id, source=reference_source,
)
hit = ref.add_feature(
    protein_id, label, start, end, feature_type="domain",
    sequence_sha256=source_sequence_sha256, source=feature_source,
    evidence=dict(reference=accession, taxon_id=taxon_id, method=method,
                  actor=curator, mapping=rationale),
)
```

An explicit `coordinate_system="0-based-half-open"` normalises an input interval once and preserves its original coordinates in the evidence. New features are candidates. Inspect `ref.annotations` before using `ref.review_feature(hit["annotation_id"], decision="accepted", actor=reviewer, reason=reason)`. You can also use `"rejected"` or `"candidate"`. Every decision appends a history entry. Acceptance records a reviewer's judgement. It does not show that a protein was expressed or a domain was active.

### Saving and plotting

Each attachment makes an independent snapshot in `adata.varm["allos_proteins"]` with the matching peptide, source, sequence digest, assertions and reviews. The genome and its file path remain external. Use native `write_h5ad` and `anndata.read_h5ad`. Slicing, `al.io.from_anndata`, `al.get.pseudobulk` and compatible `al.concat` joins keep the aligned links. Conflicting histories raise on join. Replacing the GTF clears protein links with a warning. A call to `annotate_proteins(..., overwrite=True)` replaces the matched rows, so recover the current store before editing existing reviews. Use `ref.protein(protein_id)` to inspect one sequence. Saving a standalone JSON requires a fresh filename.

The plot uses the same transcript selection and colours as the other isoform plots. Full colour and the two highest mean usage values are the defaults. Supply `transcripts=` for exact IDs or `top_n=None` to see every measured model. Protein tracks share a linear scale in amino acids. Unreviewed features stay hidden until you set `include_candidates=True`. The default side-by-side plot marks them with hatching. Rejected features stay in the underlying records. An empty track can mean no reference, no feature calls or no accepted calls. It cannot establish domain loss.

Use `layout="linked"` to place each protein above its transcript. Ribbons follow the same spliced coding path as `protein_to_genome`, so a split codon draws on both exons. On the minus strand the N terminus is at the right. The protein scale stays linear when introns are compressed. Dashed outlines mark candidates, brackets span comparison intervals and dark teal marks a feature containing a whole comparison interval.

```python
al.pl.proteins(adata, "Bin1", transcripts=["ENSMUST00000234496.1", "ENSMUST00000234857.1"],
               layout="linked", include_candidates=True)
```

### Example sources

- The original Allos *Myl6* and *Pkm* v1 snapshots describe mouse GRCm38 CDS translations from [Ensembl 102](https://ftp.ensembl.org/pub/release-102/gtf/mus_musculus/). Their four sequences also match the versioned [GENCODE M24 translations](https://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_mouse/release_M24/gencode.vM24.pc_translations.fa.gz). Each comparison interval includes every residue from the first to the last mismatch. Check `evidence["positions"]` for the individual changes.
- The [Bin1 preparation script](../scripts/prepare_proteins.py) verifies the GENCODE M24 translation file and the [Ensembl 99 mouse core](https://ftp.ensembl.org/pub/release-99/mysql/mus_musculus_core_99_38/) analysis, translation and protein feature tables. Analysis 9024 reports [Pfam](https://pfam-docs.readthedocs.io/en/latest/pfam.html) 32.0 via InterProScan 5.37-76.0. BAR (PF03114) and SH3_9 (PF14604) are candidate sequence matches. The short and long proteins carry the same SH3_9 sequence at residues 344–407 and 368–431, respectively. See [GENCODE releases](https://www.gencodegenes.org/mouse/releases.html) and [Ensembl data terms](https://www.ensembl.org/info/about/legal/disclaimer.html).

## 15. BAM and BigWig processing

**Draft for review.** [Tutorial 26](tutorials/26_bam_bigwig.ipynb) splits the bundled mouse BAM by cell type and checks each exported BigWig against the original alignments at every base of *Myl6*. The files stay external to AnnData. Allos uses pysam for alignment I/O, sorting and indexing, pyBigWig for tracks and Trackplot for plotting.

### Choose the output

| Function | What it returns |
| --- | --- |
| `al.io.split_bam` | One coordinate-sorted, indexed BAM per sample and selected group, plus optional BigWigs. Returns the manifest table. |
| `al.io.write_bigwig` | BigWigs directly from alignments without writing split BAMs. Returns the manifest table. |
| `al.io.read_bigwig` | A DataFrame indexed by genomic position, with one column per named track. |
| `al.get.coverage` | A pair of DataFrames, `.depth` and `.junctions`, accepted by `al.pl.coverage_tracks`. |
| `al.pl.coverage` | Depth from indexed BAMs or local BigWigs. BAMs can also show observed junctions. |

### Match samples before barcodes

For a concatenated object, give each sample its own file. Keys must match the sample labels exactly. These examples assume models are attached to the AnnData.

```python
bams = {"s190": "s190.bam", "s951": "s951.bam"}
opts = dict(bam=bams, sample_key="sample", barcode_key="barcode", groupby="cell_type")
rows = al.io.split_bam(adata, out_dir="tracks", bigwig=True, **opts)
depth, junctions = al.get.coverage(adata, "Myl6", **opts)
fig = al.pl.coverage(adata, "Myl6", **opts)
```

The same barcode may appear in different samples. Within one sample, the default `CB` tag must match the observation index or the specified barcode column. Set `barcode_tag` for other SAM tags. Only use `strip_suffix=True` if a final dash and digits are a formatting difference. Allos rejects collisions in the observation table and among matching BAM tags it reads. An indexed query checks only the requested locus.

Exports keep samples separate. Queries and plots pool cells with the same group label across samples. Use `groupby="sample"` to show separate libraries. When reading multiple exported BigWigs, include both sample and group in the label to avoid overwriting repeated keys.

```python
from pathlib import Path

paths = {f"{r.sample} · {r.group}": Path("tracks") / r.bigwig for r in rows.itertuples()}
fig = al.pl.coverage(adata, "Myl6", bigwig=paths)
```

### Count and scale reads

- The split preserves every matching record, including flagged reads and original tags. Coverage, read structures and observed junctions share the same default SAM exclusions (`0xF04`). These remove unmapped, secondary, supplementary, duplicate-flagged and QC-failed reads. Use `exclude_flags=0x904` for the earlier plotting behaviour, which included duplicates and QC failures. Unmapped records never contribute to depth. The default `min_mapq` is zero.
- Each aligned base contributes one unit of depth. Introns and deletions add zero. Only CIGAR `N` supplies splice evidence. Reads are counted without UMI deduplication.
- `normalization="raw"` is the default. With `"per_1000_cells"`, multiply depth by 1,000 and divide by all labelled cells in the group, including those without reads. The denominator is per sample for exports and pooled for pooled queries. Arc labels and junction tables retain raw counts. This adjustment does not correct differences in sequencing depth per cell. The native exporter supports these two units and does not run deepTools RPKM.
- BigWigs contain precomputed signal. Their values are used as stored, without grouping, rescaling or inferring junctions. Missing positions default to zero. Use `al.io.read_bigwig(paths, chrom, start, end, fill_value=None)` to retain missing values. Signed signal can be read as a table. Depth plots require nonnegative values.

### Bulk files and coordinates

For a whole BAM, omit observations to include untagged reads. Supply `n_cells` if scaling a bulk export per 1,000 cells. A gene query accepts standalone GTF models. An explicit `region=(chrom, start, end)` uses zero-based coordinates, includes the start, excludes the end and ignores gene padding. The genomic ruler displays one-based positions. Use matching assemblies and contig names.

```python
bam, _ = al.datasets.mouse_bam()
td = al.io.read_gtf(al.datasets.mouse_gtf())
rows = al.io.write_bigwig(bam=bam, out_dir="bulk_tracks")
tracks = al.get.coverage(td, "Myl6", bam=bam)
fig = al.pl.coverage(bam=bam, region=("10", 128490859, 128493875))
```

### Files on disk

Choose a new or empty output directory. Both exporters stream the BAM without requiring an input index. By default they sort inputs lacking a coordinate-sorted header in temporary storage beside the output directory. Use `sort=True` to repair an incorrect header or `sort=False` to validate order while streaming. The `threads` argument controls pysam input, sorting and indexing. Split files get a BAI index or CSI for long contigs. Allow disk space for temporary sorting and the final files.

The returned table is also saved as `manifest.tsv`. Each row records a sample and group, relative filenames, cell count, matched records and, for BigWigs, contributing alignments, filters and units. Sample totals for scanned records, missing tags, unmatched barcodes and excluded groups repeat on every row of that sample. Count these fields once per sample. Groups with labelled cells but no reads retain empty tracks when other cells in the sample match.

## Later modules

The review order follows dependencies. These names are proposals.

| Step | Current code | Design question |
| --- | --- | --- |
| 16. Remaining plots | `transcript_plots`, `composed_plots`, `atlas_plots`, `protein_plots`, `visuals`, `color_palette` | Which plotting calls belong in `pl`, with consistent labels, grouping, colours and return types? |

For each step, agree on the public call and return value, record the old behaviour in tests, implement the change and document deliberate differences. Run the tests on the installed wheel and keep the tutorial executable.
