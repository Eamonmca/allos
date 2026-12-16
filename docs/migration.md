# Migrating Allos one module at a time

The [original nbdev implementation](../legacy) is a snapshot of [main at 8676711](https://github.com/Eamonmca/allos/tree/8676711ce8d6adb0a43518691a5c830d3510a1a1). It stays outside package discovery, builds and test collection. The active source is [src/allos](../src/allos).

## 1. Datasets

**Implemented.** The three offline loaders retain the original names and return types. Importing `allos as al` makes them available directly through `al.datasets`. The [tests](../tests/test_datasets.py) cover counts, identifier consistency, indexed read access and object independence.

The larger E18 mouse brain example downloads two SiCeLoRe matrices. Its combined loader remains in the original implementation pending the concatenation review.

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
- Sequence queries use the optional `fasta` extra. Pass `reference_fasta=` when loading a GTF or retrieving the models. The FASTA is opened only for sequence queries and may need a local index.
- `al.io.from_anndata` imports counts and preserves aligned Allos models. It omits legacy live registrations with a warning. Reattach the GTF explicitly. Use native AnnData I/O for a complete analysis.
- Pigeon classification and splicing-event analysis remain in the legacy implementation.

## 4. Basic isoform plots

**Draft for review.** The [plotting tutorial](tutorials/05_isoform_plots.ipynb) uses the bundled spatial section and a separate example with simulated replicates. The only extra dependency for plotting is Matplotlib (`.[plot]`). Each function returns a figure.

| Function in `al.pl` | What it shows |
| --- | --- |
| `isoform_heatmap` | Pooled usage (PSI). Use `add_gex_band=True` only with full libraries. The strip averages gene counts per 10,000 within each group, excluding empty libraries. |
| `isoform_dotplot` | Colour shows pooled PSI. Area shows the percentage of all observations with individual PSI above `psi_threshold` (default 0.05). Observations with zero gene counts stay in the denominator. |
| `isoform_replicates` | One PSI per group and `replicate` label. Missing labels and combinations without gene counts yield no points. No statistical test is performed. |
| `isoform_stacked_bar` | Pooled PSI, with any remaining measured isoforms combined as Other. |
| `isoform_violin` | Per-observation counts including zeros, displayed on a log1p scale. The horizontal mark shows the arithmetic mean. A point denotes a constant value. |

Use `gene="Clta"` and `groupby="region"` to group by `obs["region"]`. Set `groups=` to choose their order or subset. The plots read `layers["counts"]` by default. Use `layer=` for another raw count layer.

PSI divides the sum of transcript counts by the sum of **all measured transcript counts for that gene** within the group. Unassigned reads are excluded. Zero gene counts give undefined PSI. With more than two isoforms, the default shows the two highest mean PSI values across covered groups, weighting groups equally. Use `top_n=None` for all or `transcripts=[...]` for exact IDs in your preferred order.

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

**Draft for review.** Start with `obs_qc, tx_qc = al.pp.calculate_qc_metrics(adata)`. These two tables follow the original cell or spot and transcript indices. The default source is `layers["counts"]`. Use `layer="umi"` for a different raw count layer. QC uses the same gene assignments and transcript counts as gene totals and usage. It leaves all observations and features in place.

| Table | Columns | Meaning |
| --- | --- | --- |
| Observations | `total_counts`, `n_transcripts_by_counts`, `n_genes_by_counts` | Assigned counts, distinct detected transcript IDs and distinct detected genes per cell or spot |
| Observations | `n_genes_multi_isoform` | Genes with at least two detected transcripts in the same observation |
| Observations with gene-labelled unassigned counts | `unassigned_counts`, `pct_counts_assigned` | Counts assigned only to genes in this matrix and 100 × assigned / (assigned + unassigned). Empty observations have an undefined percentage (`NaN`). |
| Transcripts | `total_counts`, `n_cells_by_counts`, `mean_counts` | Sum, number of cells or spots with positive counts and mean across all observations including zeros |
| Transcripts with an attached GTF | `transcript_length`, `transcript_biotype` | Spliced length in bases and annotated biotype. Unmatched IDs have missing length and “No model”. A model without a biotype has “Unknown”. |

Set `inplace=True` to store these columns with the prefix `allos_` in `.obs` and `.var` before writing an H5AD. This preserves existing columns such as `obs["total_counts"]`. Rerun after subsetting or changing counts to refresh the stored summaries. The plots always read the selected count layer.

### Compare groups

The four QC plots return Matplotlib figures. Omit `groupby` to summarise the entire matrix or pass an observation column and optionally `groups` to select and order labels. Colour strips use the same palette as the isoform figures. The [Colab notebook](tutorials/06_colab.ipynb) includes examples.

- `al.pl.qc_metrics(adata, groupby="cell_type")` shows the median, middle 50% and 5th–95th percentiles of per-observation metrics. Use `metrics=["total_counts", "pct_counts_assigned"]` to select columns. Undefined values are omitted from the corresponding intervals.
- `al.get.isoforms_per_gene(adata, groupby="cell_type")` counts distinct detected transcripts per gene and group. The sparse table keeps zeros. `al.pl.isoforms_per_gene` uses that calculation to show percentages among detected genes.
- `al.pl.transcript_lengths` shows the spliced lengths in kb of detected transcripts with a matched model, alongside matched and total detected transcript counts. `al.pl.transcript_biotypes` reports percentages among all detected transcripts, including those without a model.

For the three feature summaries, detection means at least `min_counts` assigned counts (default 1) **after pooling within each group**. Each detected transcript contributes once per group. Two different cells expressing different transcripts of the same gene can therefore give two pooled isoforms even when neither cell expresses both. Detection depends on group size and sequencing depth. Use a full matrix for whole-library summaries.

## Later modules

The review order follows dependencies. These names are proposals.

| Step | Current code | Design question |
| --- | --- | --- |
| 8. Concatenation and E18 example | `readers_tests` | How should repeated barcodes and differing annotation coverage be handled? |
| 9. Preprocessing | `preprocessing` | Which operations modify AnnData and which return a new object? |
| 10. Switching | `switch_search`, `diu_events` | How should `tl` distinguish pooled screens from replicate-aware tests? |
| 11. Junctions and read evidence | `junctions`, `bam_tracks`, `coverage_plots` | Which operations read a locus, and which write a file or store? |
| 12. Protein annotations | `protein_data`, `protein_annotations` | How do we retain reference identity and evidence provenance? |
| 13. Remaining plots | `transcript_plots`, `composed_plots`, `atlas_plots`, `coord_plots`, `protein_plots`, `visuals`, `color_palette` | Which plotting calls belong in `pl`, with consistent labels, grouping, colours and return types? |

For each step, agree on the public call and return value, record the old behaviour in tests, implement the change and document deliberate differences. Run the tests on the installed wheel and keep the tutorial executable.
