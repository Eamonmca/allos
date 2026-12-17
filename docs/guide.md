# Allos user guide

[Allos](../README.md) · [Plot gallery](gallery.md) · [Data sources](counts.md) · [Methods](migration.md) · [Development](#development)

## Tutorials

Open a notebook on GitHub to read the code with its saved plots and tables. To run it yourself, follow the [installation instructions](#installation).

The mouse examples use bundled data. The saved results for **07** and **24** also include optional full-matrix examples. Without the additional inputs, those cells use a smaller example or skip the optional analysis. **16** uses a [separate human GEM-X download](counts.md#human-gem-x-comparison).

| Workflow | Notebooks |
| --- | --- |
| Get started | [01 Datasets](tutorials/01_datasets.ipynb) · [02 Spatial counts](tutorials/02_spatial_counts.ipynb) · [03 Count input](tutorials/03_count_input.ipynb) |
| Annotate and plot | [04 Transcript models](tutorials/04_transcript_data.ipynb) · [05 Isoform plots](tutorials/05_isoform_plots.ipynb) · [06 Colab walkthrough](tutorials/06_colab.ipynb) |
| Prepare libraries | [07 QC](tutorials/07_quality_control.ipynb) · [08 Concatenation](tutorials/08_concatenation.ipynb) · [09 Coordinate plots](tutorials/09_coordinate_plots.ipynb) |
| Inspect evidence | [10 Read alignments](tutorials/10_read_evidence.ipynb) · [11 Metadata transfer](tutorials/11_metadata_transfer.ipynb) · [12 Exon and junction counts](tutorials/12_feature_counts.ipynb) |
| Run SwitchSearch | [13 Pseudobulk and pooled tests](tutorials/13_switch_search.ipynb) · [14 Visual cortex](tutorials/14_switch_cortex.ipynb) · [15 Tissue sections](tutorials/15_switch_spatial.ipynb) |
| Compare datasets | [16 Human GEM-X](tutorials/16_switch_gemx.ipynb) · [17 Embryonic brain](tutorials/17_switch_e18.ipynb) · [18 Postnatal brain](tutorials/18_switch_brain.ipynb) |
| Interpret switches | [19 Spatial regions](tutorials/19_switch_regions.ipynb) · [20 SwitchSearch plots](tutorials/20_switch_plots.ipynb) |
| Explore the galleries | [21 Single cells](tutorials/21_single_cell_gallery.ipynb) · [22 Spatial data](tutorials/22_spatial_gallery.ipynb) |
| Follow transcript structure | [23 Splicing events](tutorials/23_transcript_events.ipynb) · [24 Publication plots](tutorials/24_publication_plots.ipynb) · [25 Proteins](tutorials/25_protein_annotations.ipynb) |
| Export alignments | [26 BAM and BigWig processing](tutorials/26_bam_bigwig.ipynb) |

## Installation

Use Python 3.11–3.13. The base install includes AnnData, Trackplot, pysam, pyBigWig, Matplotlib and Seaborn. Add the `scanpy` extra for tissue and embedding plots and `switch` for replicate-aware SwitchSearch.

```bash
python -m pip install "allos @ git+https://github.com/Eamonmca/allos.git@scverse"
```

For all notebook dependencies including a Jupyter kernel, install from a checkout with `python -m pip install -e ".[tutorials,switch]"`. For the complete test suite, see [Development](#development).

[Open the single-cell notebook in Colab](https://colab.research.google.com/github/Eamonmca/allos/blob/scverse/docs/tutorials/21_single_cell_gallery.ipynb) or [run the spatial examples](https://colab.research.google.com/github/Eamonmca/allos/blob/scverse/docs/tutorials/22_spatial_gallery.ipynb). Start a fresh runtime and run the first cell to install Allos. Leave the private repository option off for public access.

### Run an annotated example

```python
import allos as al

cells = al.datasets.mouse_e18("umap", annotate=True)
fig = al.pl.isoform_heatmap(cells, "Clta", "cell_type", top_n=2)
```

Try the [single-cell and read gallery](tutorials/21_single_cell_gallery.ipynb), [spatial gallery](tutorials/22_spatial_gallery.ipynb) and [human GEM-X comparison](tutorials/16_switch_gemx.ipynb). The galleries use the `scanpy` and `switch` extras. From a checkout, install them with `python -m pip install -e ".[tutorials,switch]"`.

Pass `annotate=True` to any mouse count loader to include the matching transcript structures. The original counts-only calls still work. For a local human panel use `al.datasets.human_gemx("gemx.h5ad")`. See [how to download the human data and export all panels](counts.md#keep-the-tutorial-datasets-on-disk).

### Bring your own AnnData

```python
import allos as al

print(al.io.inspect_counts(adata))
ready = al.io.from_anndata(adata)
counts = ready.layers["counts"]
```

Each transcript needs a unique ID in `.var_names` and a symbol in `.var["gene_symbol"]`. For older objects where `gene_id` contains symbols such as `Myl6`, use `al.io.from_anndata(adata, gene_symbols="gene_id")`.

Allos uses a layer named `counts` if present. For older objects with just `.X`, Allos checks those values and makes an independent copy. If your counts are in a different layer, specify its name with `layer="umi"`. You can normalise `ready.X` while keeping the count layer unchanged. The [count tutorial](tutorials/03_count_input.ipynb) demonstrates both cases without downloading data.

### Start from a matrix or a pipeline output

| Input | Call |
| --- | --- |
| Cells or spots × transcripts | `al.io.from_counts(counts, obs=cells, var=transcripts)` |
| SiCeLoRe isomatrix | `al.io.read_sicelore("sample.tsv.gz", sample="s190")` |
| IsoQuant transcript counts | `al.io.read_isoquant("sample.transcript_counts.tsv", sample="s1", gene_symbols=symbols)` |
| Oxford Nanopore raw transcript MEX | `al.io.read_wf_single_cell("s1.transcript_raw_feature_bc_matrix/", gene_symbols=symbols)` |
| FLAMES | `al.io.read_flames("transcript_count.csv.gz", gene_symbols=symbols)` |

Here `symbols` is a dictionary or pandas Series mapping transcript IDs to gene symbols. Rows are observations and columns are transcripts in the returned AnnData. Use unnormalised whole counts. See the [input formats and limitations](migration.md#2-count-input).

## Try the datasets

```python
import allos as al

adata = al.datasets.mouse_spatial()
gtf = al.datasets.mouse_gtf()
bam, cells = al.datasets.mouse_bam()

print(adata.shape)  # (120, 19)
print(adata.var["gene_symbol"].unique())
print(cells["cell_type"].value_counts())
```

The [first tutorial](tutorials/01_datasets.ipynb) walks through the counts, spot coordinates, annotation and alignment metadata. All three examples ship in the wheel and work without a network connection.

| Function | Returns | Contents |
| --- | --- | --- |
| `al.datasets.mouse_spatial()` | `AnnData` | 120 spots × 19 transcripts. Original counts in `.layers["counts"]` and coordinates in `.obsm["spatial"]`. |
| `al.datasets.mouse_gtf()` | `Path` | Six genes covering the spatial example plus *Myl6* and *Pkm*. |
| `al.datasets.mouse_e18("s190")` or `"s951"` | `AnnData` | Seven genes from each E18 source matrix with original cell barcodes. |
| `al.datasets.mouse_e18("umap")` | `AnnData` | 1,121 cells with counts for seven genes and coordinates calculated from the full libraries. |
| `al.datasets.mouse_spatial(section="MOB", panel="publication")` | `AnnData` | 253 genes selected from Supplementary Table S5, with original anatomical labels. In MOB, 252 have measured transcripts. Also available for CBS1 and CBS2. |
| `al.datasets.mouse_gtf(panel="publication")` | `Path` | GENCODE M24 annotation for every measured model in the three sections. |
| `al.datasets.mouse_cortex()` | `AnnData` | 1,838 panel-positive cells from eight mice. |
| `al.datasets.mouse_brain()` | `AnnData` | 5,582 panel-positive cells from 22 libraries and five brain regions. |
| `al.datasets.human_gemx("gemx.h5ad")` | `AnnData` | 5,578 barcodes from four libraries with 72 annotated transcripts. The ONT counts are external. |
| `al.datasets.mouse_bam()` | `tuple[Path, DataFrame]` | 62 indexed *Myl6* alignments and 47 cell labels keyed by the anonymised CB tag. The reads omit sequence and quality fields. |

The spatial and alignment examples come from separate measurements. The spatial transcript IDs include their versions.

## Transcript structures

```python
import anndata as ad
import allos as al

adata = al.datasets.mouse_spatial()
td = al.io.read_gtf(al.datasets.mouse_gtf())
al.pp.annotate_transcripts(adata, td)
adata.write_h5ad("brain.h5ad")

restored = ad.read_h5ad("brain.h5ad")
clta = al.get.transcripts(restored, gene="Clta")
print(clta.transcript_lengths_table())
```

The [transcript tutorial](tutorials/04_transcript_data.ipynb) shows how to use a standalone GTF and save the matched models. A FASTA is optional and stays external.

### Compare transcript structures

```python
spots = al.datasets.mouse_spatial(annotate=True)
events = al.get.transcript_events(spots, "Snap25", "region")
print(events[["event_type", "regions"]])
al.pl.transcripts(spots, "Snap25", "region", highlight=True)
al.pl.isoform_heatmap(spots, "Snap25", "region", highlight="MXE")
```

Allos shows two full-colour structures by default. Set `highlight=True` to colour the differing exonic bases and mute shared sequence. When internal splicing also differs, overlapping end extensions use a lighter tint. Use an event code such as `"SE"` for a cassette exon or `"TES"` for a 3′ boundary. Adaptive spacing is schematic. Pass `intron_scale=1` for true genomic distance.

[Tutorial 23](tutorials/23_transcript_events.ipynb) follows these changes into the tissue and checks them against read coverage. For a pooled or pseudobulk SwitchSearch table returned with `level="transcript"`, use `al.get.switch_events(adata, results)`. [Event definitions and assumptions](migration.md#13b-transcript-differences) are available for review.

## Check count quality before annotation

Start with the unlabelled seven-gene spatial example. No GTF is needed for count summaries or filtering.

```python
data = al.datasets.mouse_spatial(full_section=True)
print(al.get.qc_summary(data))
obs_qc, tx_qc = al.pp.calculate_qc_metrics(data)
al.pl.qc_metrics(data)
al.pl.count_rank(data, min_counts=5)

rules = dict(min_counts=5, min_transcripts=3)
al.pl.qc_scatter(data, **rules)
review = al.pp.filter_cells(data, preview=True, **rules)
print(review["keep"].value_counts())
spots = al.pp.filter_cells(data, **rules)
```

The example cutoffs illustrate the workflow on this panel. Choose cutoffs on your full matrix for library QC. Filters return independent copies. Use `al.pp.filter_genes` to keep whole genes or `al.pp.filter_transcripts` to remove individual isoforms. Each supports the same preview. Removing isoforms changes subsequent gene totals and PSI.

The [QC tutorial](tutorials/07_quality_control.ipynb) walks through the plots, decisions, counts retained, GTF coverage and H5AD reload. It runs offline with the installed package and the bundled CBS1 section. The optional E18 comparison reads a separate matrix if available. See [QC definitions](migration.md#7-quality-control).

### Check whether a filter treats libraries differently

Use transcript AnnData objects with comparable features and the same count units. The overview keeps each library separate. Medians include empty cells. The two retention columns show the fractions of cells and assigned counts kept by the same rule.

```python
libraries = {"s190": first, "s951": second}
limits = dict(min_counts=2000, min_transcripts=1000)
summary = al.get.compare_qc(libraries, **limits)
al.pl.compare_qc(libraries, **limits)
al.pl.compare_gene_counts(first, second, labels=tuple(libraries), scale="cpm")
```

For sections with image coordinates, `al.pl.spatial_qc(data, **rules)` shows where the discarded spots fall. The [QC guide](migration.md#compare-libraries) explains the denominators and gives the plotting citations.

## Combine libraries and use Scanpy axes

The [concatenation tutorial](tutorials/08_concatenation.ipynb) uses both bundled E18 panels. Thirteen barcodes occur in both samples. Allos keeps each original barcode and adds the sample name to the observation index.

```python
import matplotlib.pyplot as plt
libraries = {key: al.datasets.mouse_e18(key) for key in ("s190", "s951")}
shared = al.concat(libraries, join="inner")
al.pl.compare_qc(shared, groupby="sample", min_counts=5)
fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), layout="constrained")
al.pl.qc_scatter(shared, color="sample", ax=axes[0], show=False)
al.pl.qc_metrics(shared, "sample", metrics="total_counts", kind="violin",
                 stripplot=True, ax=axes[1], show=False)
```

The example keeps the 27 shared transcript IDs. The default `al.concat(libraries)` keeps all 34 and records input membership in `varm["allos_measured"]`. [Review panel differences](migration.md#8-concatenation) before interpreting usage. These thresholds apply only to this seven-gene demonstration.

## Transfer cell labels and embeddings

For paired libraries, copy selected fields from the short-read reference `sr` to the long-read target `lr`. Supply the target first.

```python
matched = al.pp.transfer_obs(
    lr, sr, on=["sample", "barcode"], columns=["cell_type", "donor"], obsm="X_umap"
)
print(f"{matched.sum():,} of {lr.n_obs:,} cells matched")
```

This updates `lr` in place and keeps every row. Use `lr[matched]` for plots when some cells lack coordinates. Omit `on` if both objects have the same unique cell IDs. The [transfer tutorial](tutorials/11_metadata_transfer.ipynb) demonstrates repeated barcodes and partial matches.

## Sum transcript counts by gene

```python
section = al.datasets.mouse_spatial(full_section=True)
gdata = al.get.gene_counts(section)
total = al.get.gene_counts(section, include_unassigned=True)
print(gdata[:, "Myl6"].X.sum(), total[:, "Myl6"].X.sum())  # 9719 11790
```

By default, the new AnnData contains the gene totals used for isoform usage. For gene expression, `include_unassigned=True` adds molecules assigned to a gene without a transcript assignment. For a second coronal section or the olfactory bulb, use `al.datasets.mouse_spatial(section="CBS2")` or `al.datasets.mouse_spatial(section="MOB")`.

The [spatial tutorial](tutorials/02_spatial_counts.ipynb) compares both totals. You can normalise `gdata.X` independently of `gdata.layers["counts"]` and the original transcript data.

## Inspect isoform usage

Use the same counts as the plots, with or without a GTF. The table includes all measured transcripts of the gene by default. Set `top_n=2` to match the default plot for the same groups.

```python
spots = al.get.isoform_usage(restored, gene="Clta")
regions = al.get.isoform_usage(restored, gene="Clta", groupby="region", top_n=2)
print(regions[["region", "transcript_id", "transcript_count", "gene_count", "psi"]])
```

Within each region, Allos sums transcript counts and divides by the total counts for that gene across all measured isoforms. A zero gene count gives `NaN`. To pool separately for each sample in a region, add `replicate="sample"` when the sample labels are in `obs["sample"]`. The [Colab example](tutorials/06_colab.ipynb) shows this with two E18 libraries.

## Reuse pseudobulk counts and compare usage

Keep one profile per observed cell type and donor. If only pooled plots are needed, omit `replicate` for a single row per cell type.

```python
pb = al.get.pseudobulk(adata, groupby="cell_type", replicate="donor")
al.pl.isoform_heatmap(pb, "Myl6", groupby="cell_type")
screen = al.tl.switch_search(pb, groupby="cell_type", method="pooled")
results = al.tl.switch_search(pb, groupby="cell_type", method="pseudobulk", replicate="donor")
```

The pooled screen is exploratory. For biological replicates install `allos[switch]` to fit the [edgePython](https://doi.org/10.64898/2026.02.16.706223) model. Both methods return all tested gene contrasts. With `level="transcript"`, the donor model returns both count-weighted `delta_psi` and equal-replicate `replicate_delta_psi`. Paired fits use the donors covered on both sides of each gene. Check `n_pairs` for support. See the [tutorial](tutorials/13_switch_search.ipynb) and [method notes](migration.md#13-pseudobulk-and-switchsearch).

Try the [eight-mouse visual cortex example](counts.md#visual-cortex-across-eight-mice) with `al.datasets.mouse_cortex()`, `groupby="cell_class"`, `groups=["Neuron", "Glia"]`, `replicate="sample"` and `paired=True`. For independent groups, [simulation checks](migration.md#simulation-checks) found excess false discoveries under donor-to-donor variation in usage. Treat these results as exploratory.

### SwitchSearch tutorials

Start with the [within-section analysis](tutorials/19_switch_regions.ipynb) to compare *Plp1* and *Myl6* across layers of the olfactory bulb, then examine *Snap25* in the hypothalamus and midbrain. Each tutorial writes complete result tables to the working directory. The [data notes](counts.md) document how the examples were selected.

| Tutorial | Main question |
| --- | --- |
| [19 · Spatial regions](tutorials/19_switch_regions.ipynb) | How does isoform usage vary within each of the three sections for the 253 genes in Lebrigand et al. Table S5? |
| [15 · Across sections](tutorials/15_switch_spatial.ipynb) | Which comparisons can be made when measured transcript panels differ? |
| [14 · Visual cortex](tutorials/14_switch_cortex.ipynb) | Which cell-class effects persist when each mouse contributes a pair? |
| [18 · Five brain regions](tutorials/18_switch_brain.ipynb) | Which tissues came from the same mouse, and how do age and cell composition affect interpretation? |
| [17 · E18 brain](tutorials/17_switch_e18.ipynb) | How does a combined screen compare with separate library screens across eight cell types? |
| [16 · Human GEM-X](tutorials/16_switch_gemx.ipynb) | Do raw cells and pseudobulks give identical results on an external wf-single-cell dataset? |

Install the `scanpy` and `switch` extras to run the entire set. Tutorial 16 requires an [optional external input](counts.md#human-gem-x-comparison). Set `ALLOS_GEMX_H5AD` to its absolute path for offline testing. The other five tutorials use only bundled count panels.

### Plot a screen and inspect a gene

The [SwitchSearch plotting tutorial](tutorials/20_switch_plots.ipynb) follows a layer-specific change in *Plp1* from the full screen to transcript structures and tissue maps. For a smaller example, compare the same mice across cell classes.

```python
import allos as al

cells = al.datasets.mouse_cortex()
al.pp.annotate_transcripts(cells, al.datasets.mouse_gtf())
classes = ["Neuron", "Glia", "Supportive"]
pair = ("Neuron", "Glia")
tx = al.tl.switch_search(cells, "cell_class", groups=classes, method="pseudobulk",
                         replicate="sample", paired=True, level="transcript")
al.pl.switch_matrix(tx)
al.pl.switch_volcano(tx, pairs=pair)
al.pl.switch_effects(tx, pair=pair)
al.pl.isoform_replicates(cells, "Myl6", "cell_class", "sample", groups=classes)
```

By default, a hit has a BH-adjusted gene p-value ≤ 0.05 and Δπ ≥ 0.10. A change in the leading isoform is a separate observation. For pseudobulk, plots use equally weighted replicate means. Set `effect="pooled"` to see the count-weighted effect with the same test. See [plotting conventions](migration.md#switchsearch-plots) for missing pairs and cross-section comparisons.

## Plot isoforms

The [plotting tutorial](tutorials/05_isoform_plots.ipynb) uses the saved models above.

```python
fig = al.pl.isoform_heatmap(restored, gene="Clta", groupby="region")
fig.savefig("Clta.svg", bbox_inches="tight")
```

Use the same arguments with `al.pl.isoform_dotplot`, `al.pl.isoform_stacked_bar` and `al.pl.isoform_violin`. For samples in `adata.obs["sample"]`, add `replicate="sample"` to `al.pl.isoform_replicates`. Each plot returns a Matplotlib figure. The [plotting notes](migration.md#4-basic-isoform-plots) explain the two-transcript default and how counts are pooled.

### Publication plots

[Run the publication tutorial](tutorials/24_publication_plots.ipynb) for examples using the bundled alignments, E18 cells and spatial brain sections. Keep both plotting and saving inside the context. It restores Matplotlib settings when you leave it.

```python
import allos as al

cells = al.datasets.mouse_e18("umap", annotate=True)
shared = cells[:, cells.varm["allos_measured"].all(axis=1)].copy()
ids = ["ENSMUST00000218127.1", "ENSMUST00000164181.1"]
with al.pl.figure_style():  # pass "Arial" to require it, or font_dir for local fonts
    fig = al.pl.isoform_heatmap(shared, "Myl6", "cell_type", transcripts=ids, label_event="SE")
    fig.savefig("Myl6.svg")
    fig.savefig("Myl6.pdf")
```

The example keeps full colour and labels the 45-nt cassette exon. Add `highlight="SE"` to mute shared sequence. Usage here is relative to the transcripts measured in both inputs. For a panel in a larger figure, `al.pl.transcripts(shared, "Myl6", transcripts=ids, ax=ax, show_axis=False)` places the models on your axes.

| Task | Public call |
| --- | --- |
| Compare annotated transcript counts to short-read genes matched by observation name | `al.pl.qc_overview(long_reads, reference, gene_body=profiles)` |
| Draw precomputed 5′ to 3′ profiles with a 3′/5′ ratio | `al.pl.gene_body_coverage(profiles)` |
| Colour an embedding or compare tissue sections | `al.pl.group_embedding(data, "region", basis="spatial", splitby="section")` |
| Show counts or density with shorter transcript captions | `al.pl.isoform_embedding(data, "Clta", basis="spatial", compact=True)` or `al.pl.isoform_density` |
| Draw depth and junctions from tables | `al.pl.coverage_tracks(data, "Myl6", depth=depth, junctions=junctions)` |
| Fit several gene screens into one row | `al.pl.switch_volcano(results, pairs=pairs, ncols=len(pairs), compact=True)` |

For paired QC use a raw count layer on both objects. The optional profile table has positions 0–100 as rows and samples as columns. For locus-level tracks use genomic positions as the depth index, groups as columns, and `group`, `start`, `end`, `count` for zero-based half-open junctions. For BAM files continue to use `al.pl.coverage`.

### Map transcripts in tissue and on a UMAP

Install the `[scanpy]` extra for these plots. The [coordinate tutorial](tutorials/09_coordinate_plots.ipynb) runs offline with the bundled data.

```python
import allos as al

models = al.io.read_gtf(al.datasets.mouse_gtf())
spots = al.datasets.mouse_spatial(full_section=True)
cells = al.datasets.mouse_e18("umap")
al.pl.isoform_embedding(spots, "Myl6", basis="spatial", layout="above", transcript_data=models)
al.pl.isoform_density(cells, "Clta", layout="left", transcript_data=models)
```

All seven isoform plots default to `top_n=2`. Set `top_n=3` for another transcript, `top_n=None` for every ID in feature order, or `transcripts=[...]` for exact IDs in your preferred order. Selection preserves the full gene denominator.

For usage, set `metric="psi"` and choose a minimum number of gene counts per cell or spot with `min_gene_counts`. Grey marks unavailable PSI. A supported observation with zero counts for the selected transcript has PSI zero. See the [map definitions](migration.md#9-coordinate-plots) for density, normalisation and missing values.

### Inspect coverage and individual reads

The [read evidence tutorial](tutorials/10_read_evidence.ipynb) compares two *Myl6* models with the reads supporting a 45-base cassette exon. Use the cell labels returned with the example BAM. Its anonymised barcodes cannot be matched to the E18 count panels.

```python
import allos as al

bam, cells = al.datasets.mouse_bam()
td = al.io.read_gtf(al.datasets.mouse_gtf())
depth = al.pl.coverage(cells, "Myl6", bam=bam, groupby="cell_type", transcript_data=td)
reads = al.pl.read_structures(cells, "Myl6", bam=bam, groupby="cell_type", transcript_data=td)
```

With your own annotated AnnData, use `al.pl.coverage(adata, "Myl6", bam=bam, groupby="cell_type")` and the matching `al.pl.read_structures` call. Supply an indexed BAM or a mapping from sample names to indexed BAMs. Both views use [Trackplot](https://doi.org/10.1371/journal.pcbi.1011477). See [barcode matching and read counts](migration.md#10-read-evidence) before comparing groups.

### BAM and BigWig processing

[Export and verify coverage](tutorials/26_bam_bigwig.ipynb) using the same mouse example. Choose a new or empty output directory.

```python
from pathlib import Path

out = Path("myl6_tracks")
rows = al.io.split_bam(cells, bam=bam, groupby="cell_type", out_dir=out, bigwig=True)
paths = {r.group: out / r.bigwig for r in rows.itertuples()}
tracks = al.get.coverage(cells, "Myl6", bam=bam, groupby="cell_type", transcript_data=td)
fig = al.pl.coverage(td, "Myl6", bigwig=paths)
```

Each split BAM keeps all matching records and their tags. BigWigs contain filtered depth. Use `al.io.write_bigwig` to skip the split BAMs, or `al.io.read_bigwig` for an exact genomic interval. Only BAMs provide observed splice junctions and individual reads. See [multi-library matching, filtering and normalisation](migration.md#15-bam-and-bigwig-processing).

## Exon and junction counts

Use an annotated transcript matrix to see which features its assignments imply. Read an indexed BAM or a SiCeLoRe junction matrix for local splice support.

```python
import allos as al

td = al.io.read_gtf(al.datasets.mouse_gtf())
bam, cells = al.datasets.mouse_bam()
spots = al.datasets.mouse_spatial()
al.pp.annotate_transcripts(spots, td)
exons = al.get.project_counts(spots, "exon", gene="Clta")
junctions = al.get.project_counts(spots, "junction", gene="Clta")
reads = al.io.read_bam_junctions(bam, cells, "Myl6", transcript_data=td)
# For an existing SiCeLoRe file
# umis = al.io.read_sicelore_junctions("sample_juncmatrix.txt.gz")
```

Each result is a separate AnnData with raw counts in `.layers["counts"]`. Check `.uns["allos"]["source"]` and `.uns["allos"]["unit"]` before comparing results. The [feature count tutorial](tutorials/12_feature_counts.ipynb) traces a shared *Clta* exon through two different junctions. See [counting rules](migration.md#12-exon-and-junction-counts).

## Spatial isoform counts

```python
section = al.datasets.mouse_spatial(full_section=True)
print(section.shape)  # (2560, 50)
print(section.layers["counts"].sum())  # 80679
```

For a second coronal section or the olfactory bulb, use `al.datasets.mouse_spatial(section="CBS2")` or `al.datasets.mouse_spatial(section="MOB")`.

The [spatial tutorial](tutorials/02_spatial_counts.ipynb) maps two transcripts each for *Myl6*, *Clta* and *Snap25*. From a checkout, install Scanpy and a notebook kernel with `python -m pip install ".[tutorials]"`. The [seven-gene subset](counts.md) retains all 2,560 tissue spots from the CBS1 section of [Lebrigand et al. (2023)](https://doi.org/10.1093/nar/gkad169). Counts without a transcript assignment are available separately in `section.obsm["unassigned"]`.

## Protein annotations

[Compare the coding products of two mouse isoforms](tutorials/25_protein_annotations.ipynb) using the existing transcript models. The extra 72 coding bases in one *Bin1* transcript move an SH3 prediction by 24 amino acids. Both matches cover the same amino-acid sequence and genomic blocks.

```python
import allos as al

cells = al.datasets.mouse_cortex(annotate=True)
pair = ["ENSMUST00000234496.1", "ENSMUST00000234857.1"]
ref = al.ProteinAnnotations.example("Bin1")
al.pp.annotate_proteins(cells, ref, taxon_id=10090)
models = al.get.proteins(cells, "Bin1")
hits = al.get.protein_features(cells, "Bin1", include_candidates=True)
fig = al.pl.proteins(cells, "Bin1", transcripts=pair, include_candidates=True)
```

Hatching marks candidate features in the side-by-side layout. In the linked layout, dashed outlines mark candidates. Only accepted annotations appear by default. Omit the attachment step to inspect coding lengths directly from a GTF. The [reference and review rules](migration.md#14-protein-annotations) explain how to load your own records, project residues and save the result.

## Development

Edit [src/allos](../src/allos) and keep examples in [docs/tutorials](tutorials). Each tutorial imports the installed package. The [migration guide](migration.md) tracks which modules have moved and what to review next.

```bash
python -m pip install -e ".[test,tutorials,dev]"
python -m pytest -q
ruff check src tests
ruff format --check src tests
python -m build
```

The test workflow builds a source distribution and then a wheel. It installs the wheel and runs [pytest](../tests) and the tutorial notebooks against the installed files.

## Citation

McAndrew E., Diamant A., Vassaux G., Barbry P., Lebrigand K. (2026). [Allos: an integrated Python toolkit for isoform-level single-cell and spatial in-situ transcriptomics](https://www.biorxiv.org/content/10.64898/2026.03.24.713944v1). bioRxiv.

When publishing coverage or read structure plots, please also cite Zhang Y., Zhou R., Liu L., Chen L., Wang Y. (2023). [Trackplot: A flexible toolkit for combinatorial analysis of genomic data](https://doi.org/10.1371/journal.pcbi.1011477). *PLoS Computational Biology* 19(9), e1011477.

[Apache License 2.0](../LICENSE)
