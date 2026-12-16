<p align="center">
  <img src="resources/readme_figs/allos.png" alt="Allos" width="300"/>
</p>

<h2 align="center">An integrated Python toolkit for isoform-level single-cell and spatial transcriptomics</h2>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache_2.0-3577a6" alt="Apache 2.0 license"/></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/python-3.10%E2%80%933.12-3776ab" alt="Python 3.10 to 3.12"/></a>
  <a href="examples/switch_search.md"><img src="https://img.shields.io/badge/guide-SwitchSearch-16836e" alt="SwitchSearch guide"/></a>
  <a href="tutorial_notebooks/01_mouse.ipynb"><img src="https://img.shields.io/badge/notebook-mouse_examples-e28c19" alt="Mouse tutorial"/></a>
</p>

---

**Allos** connects transcript counts to exon structures, splice junctions, aligned reads and protein sequences. It works with [AnnData](https://anndata.readthedocs.io/) and [Scanpy](https://scanpy.readthedocs.io/) so you can follow an isoform switch from a single-cell screen to the reads that support it, or map individual transcripts across a tissue section.

In the E18 mouse brain data below, one *Pkm* transcript accounts for **98%** of *Pkm* counts in radial glia and **14%** in mature glutamatergic neurons. A gene-level count alone cannot show that change in usage.

[Installation](#installation) · [Mouse walkthrough](tutorial_notebooks/01_mouse.ipynb) · [Figure code](examples/readme_figures.py) · [McAndrew *et al.*, 2026](https://www.biorxiv.org/content/10.64898/2026.03.24.713944v1)

---

## SwitchSearch — transcriptome-wide isoform switch screening

`SwitchSearch` tests for differential isoform usage across cell types. The pooled screen uses Pearson’s χ² test when expected counts are sufficient and Fisher’s test for sparse tables. For wider tables it estimates Fisher’s p-value by Monte Carlo sampling. For biological replicates, use [pseudobulk DiffSplice](examples/switch_search.md).

The mouse loader joins two libraries to their cell labels by sample and barcode. It returns **1,121 cells × 31,986 transcripts** across eight cell types. The first call downloads the count matrices from GEO.

```python
from allos.readers_tests import process_mouse_data
from allos.switch_search import SwitchSearch

adata = process_mouse_data()
screen = SwitchSearch(adata, group_columns="cell_type", n_jobs=1)
results = screen.find_switches_chi2(return_all=True)
```

`return_all=True` keeps the background genes for plotting. The four contrasts below come from a screen of all 28 cell-type pairs. Allos adjusts the p-values across all tested genes and contrasts together.

```python
from examples.readme_figures import volcanoes

fig = volcanoes(results)
```

<p align="center">
  <img src="resources/readme_figs/volcano.png" alt="Four E18 mouse brain volcano plots with 21, 20, 10 and 37 genes passing both cutoffs" width="860"/>
  <br/><sub><em>Orange points meet both thresholds (Δπ ≥ 0.15 and gene FDR ≤ 0.05). IP denotes intermediate progenitors and RG denotes radial glia.</em></sub>
</p>

Δπ measures the largest combined change in usage of up to two isoforms moving in the same direction. The volcano plots give it the sign of the largest individual shift, using the first group minus the second. See the [SwitchSearch guide](examples/switch_search.md) for paired models, effect sizes and event classification.

---

## Composed plots — transcript structure meets quantification

Run these snippets in order from the repository root. The left-hand panels show the two most abundant transcripts for each gene, with one colour per transcript. The examples use the bundled mouse annotation and the raw counts loaded above.

```python
from allos import composed_plots as cp
from allos.datasets import mouse_gtf
from allos.transcript_data import TranscriptData
from examples.readme_figures import COLORS, LABELS, SHORT

td = TranscriptData(str(mouse_gtf()))
common = dict(
    transcript_data=td, adata=adata, group_col="cell_type", top_n=2,
    visible_groups=list(LABELS), group_labels=SHORT, label_rot=0,
    group_color_map=COLORS,
    publication=cp.PublicationStyle(8.7, 3.0, font_size=8.5, panel_bounds=(0.415, 0.84),
                                    font_family="Liberation Sans"),
)
```

### Heatmap

Each tile shows the fraction of a gene’s pooled counts assigned to that transcript (PSI). The top strip shows mean gene expression in counts per 10,000.

```python
fig, *_ = cp.plot_isoform_heatmap_composed(
    **common, gene_id="Pkm", add_gex_band=True,
    add_group_color_band=True, show_percentages=True,
)
```

<p align="center">
  <img src="resources/readme_figs/heatmap_pkm.png" alt="Pkm exon models and isoform fractions across eight cell types" width="820"/>
  <br/><sub><em>The two most abundant Pkm transcripts use different internal exons.</em></sub>
</p>

### Dotplot

Colour shows pooled PSI. Dot area shows the fraction of cells in the group whose individual PSI exceeds 5%.

```python
fig, *_ = cp.plot_isoform_dot_composed(**common, gene_id="Clta")
```

<p align="center">
  <img src="resources/readme_figs/dotplot_clta.png" alt="Clta isoform usage and prevalence across eight cell types" width="820"/>
  <br/><sub><em>The leading Clta transcript differs between radial glia and mature glutamatergic neurons.</em></sub>
</p>

### Violin

Violin widths show how often cells have a given transcript count. Horizontal marks indicate mean counts, and the vertical axis uses log(1 + count) spacing.

```python
fig, *_ = cp.plot_isoform_violin_composed(**common, gene_id="Myl6")
```

<p align="center">
  <img src="resources/readme_figs/violin_myl6.png" alt="Per-cell counts for two Myl6 transcripts, including cells with zero counts" width="820"/>
</p>

### Stacked bar

Each column represents all *Clta* counts in one cell type. Blue and orange show the two most abundant transcripts across the dataset. Grey groups all remaining isoforms.

```python
fig, *_ = cp.plot_isoform_stacked_bar_composed(
    **common, gene_id="Clta", show_percentages=True,
)
```

<p align="center">
  <img src="resources/readme_figs/stacked_bar_clta.png" alt="Stacked Clta fractions showing a change in the leading isoform between radial glia and neurons" width="820"/>
</p>

### UMAP

Compute the embedding from gene totals, then colour the same cells by their original transcript counts. The [embedding helper](examples/readme_figures.py) uses Scanpy with a fixed random seed.

```python
from allos.atlas_plots import plot_isoform_coordinates
from examples.readme_figures import embed, top_ids

embed(adata)
ids = top_ids(adata, "Clta", 3)
maps = dict(basis="X_umap", layout="strips", highlight="differences")
fig, *_ = plot_isoform_coordinates(adata, td, "Clta", ids, **maps)
```

<p align="center">
  <img src="resources/readme_figs/umap_clta.png" alt="Three Clta isoforms over the same gene-level UMAP, coloured by log-transformed counts" width="820"/>
</p>

### Density

The same embedding can show a Gaussian-weighted local mean count. All three panels share a colour scale. Areas with little support remain unshaded.

```python
fig, *_ = plot_isoform_coordinates(
    adata, td, "Clta", ids, **maps, mode="Density", density_style="surface",
)
```

<p align="center">
  <img src="resources/readme_figs/density_clta.png" alt="Local mean counts of the same three Clta isoforms on the E18 UMAP" width="820"/>
</p>

### Replicate concordance

Each point represents one library’s pooled PSI within a cell type. These two libraries illustrate variation between batches. Biological inference requires appropriate independent samples.

```python
fig, *_ = cp.plot_isoform_replicates_composed(
    **common, gene_id="Clta", replicate_col="batch", box_overlay=False,
)
```

<p align="center">
  <img src="resources/readme_figs/replicates_clta.png" alt="Per-library Clta fractions for eight cell types and two transcripts" width="820"/>
</p>

---

## Coverage plots — read-level validation

The [coverage example](examples/readme_figures.py) reads the bundled *Myl6* BAM, groups alignments by barcode and passes depth and splice junction counts to `plot_read_evidence`. Each track contains eight alignments. See the [BAM and BigWig guide](examples/bam_tracks.md) for larger datasets.

```python
from examples.readme_figures import myl6_coverage

fig = myl6_coverage()
```

<p align="center">
  <img src="resources/readme_figs/coverage_myl6.png" alt="Myl6 aligned-read depth and labelled junction arcs in three cell types" width="820"/>
  <br/><sub><em>In this small example, 3 of 8 radial glia reads and 8 of 8 mature glutamatergic reads skip the 45-base cassette exon.</em></sub>
</p>

---

## Protein domain overlay

*Myl6-206* includes the 45-base cassette exon shown in the read tracks above. Translation stops within that exon. Both proteins are **151 amino acids long**, with five differences near the C-terminus.

```python
from examples.readme_figures import myl6_domains

fig = myl6_domains(td)
```

<p align="center">
  <img src="resources/readme_figs/protein_myl6.png" alt="Myl6-201 has three SMART EF-hand matches and Myl6-206 has two. At residues 143, 144, 147, 148 and 150, the two sequences differ by E/A, L/F, M/H, V/I and N/S respectively." width="820"/>
  <br/><sub><em>Only Myl6-201 has a SMART EF-hand match at residues 123–151 (dark teal). The brackets mark the 12 residues shown below, with the five differences in blue and orange.</em> · <a href="resources/readme_figs/protein_myl6.svg">Editable SVG</a></sub>
</p>

The [figure helper](examples/readme_figures.py) checks each protein sequence against its Ensembl fingerprint before plotting SMART matches (SM00054). A missing match alone cannot establish loss of function. For a live lookup, use `ProteinData(td, provider="ensembl")` from `allos.protein_data`. The built-in `plot_protein_example("Myl6")` shows the sequence comparison alone.

---

## Spatial isoform resolution

The bundled spatial example contains **120 measured mouse brain spots**. The maps show the same three *Clta* transcripts in the same order as the UMAP. Each dot is a measured spot, with no interpolation between spots.

```python
from allos.datasets import mouse_spatial

spatial = mouse_spatial()
fig, *_ = plot_isoform_coordinates(
    spatial, td, "Clta", ids, basis="spatial", flip_y=True,
    layout="strips", highlight="differences",
)
```

<p align="center">
  <img src="resources/readme_figs/spatial_clta.png" alt="Measured Clta counts across 120 mouse brain spots, aligned to three transcript models" width="820"/>
</p>

---

## Features

- **Data and QC** — read SiCeLoRe matrices, transfer annotations, inspect transcript coverage and aggregate transcripts to genes.
- **Analysis** — screen pooled counts, model biological replicates with edgePython, and link differential usage to exon and junction changes.
- **Visualisation** — combine transcript structures with cell-level distributions, group summaries, tissue coordinates, read tracks and protein annotations.

---

## Installation

```bash
git clone https://github.com/Eamonmca/allos.git
cd allos
python -m pip install .
```

For the pinned development environment, follow the [Python 3.11 setup guide](nbs/index.ipynb). The [mouse walkthrough](tutorial_notebooks/01_mouse.ipynb) runs offline after installation and covers alignment splitting, spatial expression and protein tracks.

### Recreate the figures

Run the [figure script](examples/readme_figures.py) from the repository root in an environment with Allos installed. The snippets above introduce the main calls. The script sets the exact group order, colours, labels and panel sizes.

```bash
python examples/readme_figures.py --out outputs/readme_figs
```

On first use, `process_mouse_data()` retrieves [GSM3748087](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM3748087) and [GSM3748089](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM3748089). Set `ALLOS_CACHE_DIR` to reuse cached `mouse_1.txt.gz` and `mouse_2.txt.gz` files. Add `--skip-benchmark` to omit timing. The [dataset guide](nbs/index.ipynb) describes the separate barcode table for the small BAM.

---

## SwitchSearch performance

<p align="center">
  <img src="resources/readme_figs/benchmark.png" alt="Median runtime and gene tests for pooled SwitchSearch and paired DiffSplice on seven cell types" width="680"/>
</p>

The [benchmark](benchmarks/switch_search.py) used 1,105 cells from seven cell types with at least ten cells in each library. Both workflows ran 21 pairwise contrasts with one worker and `min_reads=30`. Runtime is the median of three timed runs after one warm-up. The second panel counts gene–contrast tests after each workflow’s filters. Timings depend on the machine and software environment. This run used Python 3.12, SciPy 1.17.0 and edgePython 0.5.1 on Linux.

---

## Modules

| Module | Purpose |
| --- | --- |
| `allos.datasets` and `allos.readers_tests` | Load the mouse examples and SiCeLoRe count matrices |
| `allos.preprocessing` | Check data quality, transfer labels and calculate gene totals |
| `allos.switch_search` | Run pooled and replicate-aware tests and plot contrasts |
| `allos.diu_events` and `allos.junctions` | Interpret switches and inspect splice junctions |
| `allos.transcript_data` and `allos.transcript_plots` | Parse annotations and draw exon structures |
| `allos.quant_plots` and `allos.composed_plots` | Pair usage estimates with transcript models |
| `allos.atlas_plots` and `allos.coord_plots` | Map isoforms, compare protein products and inspect read evidence |
| `allos.bam_tracks` and `allos.coverage_plots` | Split alignments, generate BigWigs and visualise coverage |
| `allos.protein_data`, `allos.protein_annotations` and `allos.protein_plots` | Retrieve, curate and display protein features |

---

## Tutorials

| Guide | Topics |
| --- | --- |
| [Mouse walkthrough](tutorial_notebooks/01_mouse.ipynb) | Offline *Myl6*, *Snap25* and *Pkm* examples |
| [SwitchSearch](examples/switch_search.md) | Pooled and paired tests, volcano plots and event classes |
| [BAM and BigWig tracks](examples/bam_tracks.md) | Barcode matching, normalisation and track export |
| [Plot gallery](examples/transcript_plot_gallery.py) | Generate a standalone gallery with `python examples/transcript_plot_gallery.py --out outputs/gallery` |

---

## Citation

> McAndrew E., Diamant A., Barbry P., Vassaux G., Lebrigand K. (2026).  
> **Allos: an integrated Python toolkit for isoform-level single-cell and spatial in-situ transcriptomics.**  
> [bioRxiv 10.64898/2026.03.24.713944](https://www.biorxiv.org/content/10.64898/2026.03.24.713944v1)

---

## Contributing

Allos uses [nbdev](https://nbdev.fast.ai/). Edit the numbered notebooks in `nbs/` and commit the exported Python modules alongside them. The [development guide](nbs/index.ipynb) includes the pinned environment and build checks.

```bash
python -m pip install -e '.[dev]'
nbdev-export
MPLBACKEND=Agg python -m pytest -q
```

---

## License

Released under the [Apache 2.0 License](LICENSE). © 2024 Anna Diamant, Eamon McAndrew, Université Côte d’Azur.
